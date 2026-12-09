/*
MIT License

Copyright (c) 2025 bistoyek21 R.I.C.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/

//g++ -std=c++17 main.cpp -o app -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lsfml-graphics -lsfml-window -lsfml-system && ./app
// Add -lws2_32 on Windows
//
// bot-ppo-fap : PURE PPO fine-tuning of the bot-bc-fap policy network.
//   * network  : PlayerPolicyNet from bot-bc-fap/Modules.hpp (unchanged architecture)
//   * init     : weights of bot-bc-fap (bots/bot-bc-fap/backup/model.pt) - NOT trained from scratch,
//                NO teacher / KD / EWC / BC loss anywhere. The only learning signal is the PPO objective.
//   * resume   : once bots/bot-ppo-fap/backup/model.pt exists it takes priority over the bc-fap weights.

#include "Modules.hpp"          // PlayerPolicyNet, ValueNet, TORCH_MODULE etc.

const std::string bot_code = "bot-ppo-fap", backup_path = "bots/bot-ppo-fap/backup";
// weights to start from (the bot-bc-fap model that produced the evaluation log)
const std::string init_weights_path = "bots/bot-bc-fap/backup/model.pt";

class Agent {
public:
    Agent(bool training = true,
          int T = 1024,
          const std::string &model_dir = backup_path)
        : training_(training), T_(T), model_dir_(model_dir)
    {
        prev_action_ = torch::tensor({5}, torch::kLong);   // same "start" token as bot-bc-fap

        std::filesystem::create_directories(model_dir_);
        log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);

        // ---- 1. policy network: load checkpoint, never start from scratch ----
        model_ = PlayerPolicyNet();
        std::string src;
        if (std::filesystem::exists(model_dir_ + "/model.pt"))
            src = model_dir_ + "/model.pt";                 // resume PPO
        else if (std::filesystem::exists(init_weights_path))
            src = init_weights_path;                        // first PPO run: start from bc-fap weights
        else {
            std::cerr << "[bot-ppo-fap] ERROR: no checkpoint found.\n"
                      << "  put the bot-bc-fap weights at: " << init_weights_path << std::endl;
            throw std::runtime_error("bot-ppo-fap: missing checkpoint " + init_weights_path);
        }
        torch::load(model_, src);
        model_->to(torch::kCPU);
        model_->eval();       // the net has no dropout, eval() just makes that explicit

        // AFC backbone + FAP prediction heads are not part of the PPO objective -> frozen
        for (auto &p : model_->afc->parameters()) p.set_requires_grad(false);
        for (auto &h : model_->pred_heads)
            for (auto &p : h->parameters()) p.set_requires_grad(false);

        // ---- 2. critic (new, trained from rollouts only) ----
        value_ = ValueNet();
        if (std::filesystem::exists(model_dir_ + "/value.pt")) {
            try { torch::load(value_, model_dir_ + "/value.pt"); } catch (...) { log("value.pt unreadable, fresh critic"); }
        }
        value_->to(torch::kCPU);

        // ---- 3. rollout counter (controls critic warm-up) ----
        {
            std::ifstream f(model_dir_ + "/ppo_state.txt");
            if (f) f >> rollouts_;
        }

        // ---- 4. optimisers (policy part of the network + critic) ----
        if (training_) {
            for (auto &kv : model_->named_parameters()) {
                const std::string k = kv.key();
                if (k.rfind("tf_policy", 0) == 0 || k.rfind("policy_head", 0) == 0 ||
                    k.rfind("proj_in", 0) == 0    || k.rfind("proj_norm", 0) == 0  ||
                    k == "cls_token" || k == "pos_embed")
                    policy_params_.push_back(kv.value());
            }
            opt_policy_ = std::make_unique<torch::optim::Adam>(
                policy_params_, torch::optim::AdamOptions(LR_POLICY));
            opt_value_  = std::make_unique<torch::optim::Adam>(
                value_->parameters(), torch::optim::AdamOptions(LR_VALUE));
            try { if (std::filesystem::exists(model_dir_ + "/policy_opt.pt"))
                      torch::load(*opt_policy_, model_dir_ + "/policy_opt.pt"); } catch (...) {}
            try { if (std::filesystem::exists(model_dir_ + "/value_opt.pt"))
                      torch::load(*opt_value_, model_dir_ + "/value_opt.pt"); } catch (...) {}
        }

        log("=========\nbot-ppo-fap  (pure PPO, no teacher)");
        log("Agent parameters: " + std::to_string(param_count()));
        log("Training         : " + std::to_string(training_));
        log("T (rollout)      : " + std::to_string(T_));
        log("Weights loaded   : " + src);
        log("PPO rollouts done: " + std::to_string(rollouts_));
    }

    ~Agent() {
        if (training_) save_checkpoint();
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Total Actions        : " + std::to_string(total_actions_));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Failures     : " + std::to_string(overall_failures_));
        log("Wall Collisions   (-): " + std::to_string(failures_[0]));
        log("Adjancent Enemies (-): " + std::to_string(failures_[1]));
        log("Flanking Enemies  (-): " + std::to_string(failures_[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Success      : " + std::to_string(overall_success_));
        log("Wall Collisions   (+): " + std::to_string(success_[0]));
        log("Adjancent Enemies (+): " + std::to_string(success_[1]));
        log("Flanking Enemies  (+): " + std::to_string(success_[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log_file_.close();
    }

    // ---------------------------------------------------------------
    //  observe - called by Custom::bot() BEFORE predict() with the
    //  player's current kills / hp. Turns the change since the previous
    //  frame into the reward of the previous action.
    // ---------------------------------------------------------------
    void observe(float kills, float hp) {
        if (training_ && awaiting_reward_ && have_stats_ && !buf_reward_.empty()) {
            float dk  = kills - prev_kills_;
            float dhp = (hp - prev_hp_) / 1000.0f;
            float r = KILL_W * std::max(dk, 0.0f)
                    + (dhp < 0 ? HP_LOSS_W * dhp : HP_GAIN_W * dhp)
                    + ALIVE_W;
            buf_reward_.back() += r;
            awaiting_reward_ = false;
        }
        prev_kills_ = kills;
        prev_hp_    = hp;
        have_stats_ = true;
    }

    // ---------------------------------------------------------------
    //  predict - called every environment step
    // ---------------------------------------------------------------
    int predict(const std::vector<float>& obs) {
        auto state = torch::tensor(obs, torch::kFloat32).view({1, num_channels_, grid_size_, grid_size_});

        cur_ = run_policy(state);

        // a full rollout is waiting: its last reward has just been delivered by observe(),
        // and V(current state) is the bootstrap value -> run PPO, then act with the new weights
        if (training_ && train_pending_) {
            train(cur_.value);
            cur_ = run_policy(state);
        }
        cur_valid_ = true;

        // rule-based success / failure counters (same definitions as the bc-fap log)
        int failure_type = -1, success_type = -1;
        rule_stats(state, cur_.action, failure_type, success_type);
        if (failure_type != -1) ++failures_[failure_type], ++overall_failures_;
        if (success_type != -1) ++success_[success_type], ++overall_success_;
        ++total_actions_;

        return cur_.action;
    }

    // ---------------------------------------------------------------
    //  update - called after the action is actually executed
    // ---------------------------------------------------------------
    void update(int action, bool imitate) {
        if (!cur_valid_) return;
        cur_valid_ = false;
        if (action < 0 || num_actions_ <= action) action = 0;

        // a step is only used for PPO when the executed action is the one the policy sampled
        // (human takeover, the 'm' override in Custom::bot, ... are excluded from the loss)
        const bool on_policy = !imitate && action == cur_.action;

        prev_action_ = torch::tensor({action}, torch::kLong);
        win_.push_back(cur_.token);
        if ((int)win_.size() > WINDOW - 1) win_.pop_front();

        if (!training_) return;
        buf_tokens_.push_back(cur_.token);
        buf_mask_.push_back(cur_.mask);
        buf_action_.push_back(cur_.action);
        buf_logp_.push_back(cur_.logp);
        buf_value_.push_back(cur_.value);
        buf_valid_.push_back(on_policy ? 1.0f : 0.0f);
        buf_reward_.push_back(0.0f);
        awaiting_reward_ = true;
        if ((int)buf_action_.size() >= T_) train_pending_ = true;
    }

    // human can take over with the usual switch key; PPO simply ignores those frames
    bool is_manual() { return flip_; }
    bool flip()      { flip_ ^= 1; return true; }
    bool in_training() { return is_training_; }

private:
    // ================================================================
    //  hyper-parameters
    // ================================================================
    static constexpr int   num_actions_ = 7, num_channels_ = 32, grid_size_ = 31;
    static constexpr int   WINDOW = 31;                    // = PlayerPolicyNetImpl::WINDOW_SIZE

    // PPO (kept small: we fine-tune a pretrained policy, not learn from scratch)
    static constexpr float GAMMA = 0.99f, GAE_LAMBDA = 0.95f, CLIP = 0.1f;
    static constexpr float LR_POLICY = 2e-5f, LR_VALUE = 3e-4f;
    static constexpr float ENT_COEF = 0.003f, VF_COEF = 0.5f, MAX_GRAD_NORM = 0.5f;
    static constexpr float TARGET_KL = 0.02f;
    static constexpr int   EPOCHS = 4, MINIBATCH = 128;
    static constexpr int   VALUE_WARMUP_ROLLOUTS = 3;     // critic-only rollouts before the policy moves

    // reward shaping (all in one place, tune freely)
    static constexpr float KILL_W = 1.0f;                  // per kill
    static constexpr float HP_LOSS_W = 0.5f;               // per 1000 hp lost
    static constexpr float HP_GAIN_W = 0.1f;               // per 1000 hp gained
    static constexpr float ALIVE_W = 0.0f;                 // per frame

    // same action filtering as bc_inference() in bot-bc-fap
    static constexpr bool MASK_NOOP_AND_ACTION1 = true;    // actions 0 and 1 only when forced (bc-fap "[1]")

    // ================================================================
    //  one decision of the policy
    // ================================================================
    struct Step {
        torch::Tensor token;     // [token_dim] cached AFC/B/C feature (detached)
        torch::Tensor mask;      // [N_ACTIONS] bool, valid actions
        int   action = 0;
        float logp = 0, value = 0;
    };

    // ---- state[0][ch][r][c] helpers (center cell = 15,15) --------------------------------
    static constexpr int CTR = grid_size_ / 2;

    // Valid-action mask. This is the bc_inference() post-processing of bot-bc-fap rewritten as a
    // proper action mask, so that the sampled action and its log-prob stay on-policy for PPO.
    torch::Tensor valid_action_mask(const torch::Tensor &state) {
        auto a = state.accessor<float, 4>();
        const int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1};
        const int dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};

        bool forced_attack = false, enemy_adjacent = false;
        for (int i = 0; i < 4; ++i) {
            float w = a[0][20 + i][CTR][CTR];
            for (int j = 0; j < 3; ++j)
                if (a[0][8 + j][CTR + dx1[i]][CTR + dy1[i]] != 0) {
                    if (w != 0) forced_attack = true;
                    enemy_adjacent = true;
                }
        }

        bool m[num_actions_];
        for (int i = 0; i < num_actions_; ++i) m[i] = false;
        if (forced_attack) {
            m[1] = true;                                   // facing an adjacent enemy -> attack
        } else {
            m[0] = !MASK_NOOP_AND_ACTION1;
            m[1] = !MASK_NOOP_AND_ACTION1;
            m[2] = enemy_adjacent;
            for (int i = 0; i < 4; ++i)
                m[3 + i] = (a[0][15][CTR + dx2[i]][CTR + dy2[i]] != 0);   // not a wall
            bool any = false;
            for (int i = 0; i < num_actions_; ++i) any = any || m[i];
            if (!any) m[0] = true;                         // boxed in: fall back to no-op
        }
        auto mask = torch::zeros({num_actions_}, torch::kBool);
        for (int i = 0; i < num_actions_; ++i) mask[i] = m[i];
        return mask;
    }

    // success / failure bookkeeping, same definitions as bc_inference() (used for the log only)
    void rule_stats(const torch::Tensor &state, int act, int &failure_type, int &success_type) {
        auto a = state.accessor<float, 4>();
        const int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1};
        const int dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};
        bool not_failed = false;
        failure_type = -1; success_type = -1;

        for (int i = 0; i < 4; ++i) {
            float w = a[0][20 + i][CTR][CTR];
            for (int j = 0; j < 3; ++j)
                if (a[0][8 + j][CTR + dx1[i]][CTR + dy1[i]] != 0 && w != 0) {
                    if (act == 1) failure_type = -1, success_type = 1, not_failed = true;
                    if (act != 1 && !not_failed) failure_type = 1;
                }
        }
        if (failure_type == -1)
            for (int i = 0; i < 4; ++i) {
                float w = a[0][20 + i][CTR][CTR];
                for (int j = 0; j < 3; ++j)
                    if (a[0][8 + j][CTR + dx1[i]][CTR + dy1[i]] != 0 && !w) {
                        if (act == 2) failure_type = -1, success_type = 2, not_failed = true;
                        if (act != 2 && !not_failed) failure_type = 2;
                    }
            }
        if (failure_type == -1) {
            bool happened = false;
            for (int i = 0; i < 4; ++i)
                if (a[0][15][CTR + dx2[i]][CTR + dy2[i]] == 0) {
                    if (act == 3 + i) failure_type = 0;
                    happened = true;
                }
            if (failure_type == -1 && happened && success_type == -1) success_type = 0;
        }
    }

    // forward one frame (no autograd); window = last <=30 committed tokens + this frame
    Step run_policy(const torch::Tensor &state) {
        torch::NoGradGuard ng;
        Step s;
        s.token = model_->encode_token(state, prev_action_).squeeze(0).detach();   // [token_dim]

        std::vector<torch::Tensor> seq(win_.begin(), win_.end());
        seq.push_back(s.token);
        auto window = torch::stack(seq, 0).unsqueeze(0);                            // [1, L, token_dim]

        auto lf = model_->forward_window(window);
        auto logits = lf.first, feat = lf.second;

        s.mask = valid_action_mask(state);
        auto masked   = logits.masked_fill(torch::logical_not(s.mask).unsqueeze(0), -1e9);
        auto logp_all = torch::log_softmax(masked, -1);                             // [1, 7]

        int act;
        if (training_) act = torch::multinomial(logp_all.exp(), 1).item<int>();     // sample (PPO)
        else           act = masked.argmax(-1).item<int>();                         // greedy (eval)

        s.action = act;
        s.logp   = logp_all[0][act].item<float>();
        s.value  = value_->forward(feat).item<float>();
        return s;
    }

    // ================================================================
    //  PPO update
    // ================================================================
    void train(float last_value) {
        is_training_ = true;
        const auto t0 = std::chrono::steady_clock::now();
        const int N = (int)buf_action_.size();
        const bool warm = rollouts_ < VALUE_WARMUP_ROLLOUTS;      // critic-only phase
        std::cout << "PPO update #" << rollouts_ << (warm ? " (critic warm-up)" : "") << " ..." << std::endl;

        // ---- GAE ----
        std::vector<float> adv(N), ret(N);
        float gae = 0.0f, ep_return = 0.0f;
        for (int t = N - 1; t >= 0; --t) {
            float v_next = (t == N - 1) ? last_value : buf_value_[t + 1];
            float delta  = buf_reward_[t] + GAMMA * v_next - buf_value_[t];
            gae = delta + GAMMA * GAE_LAMBDA * gae;
            adv[t] = gae;
            ret[t] = gae + buf_value_[t];
            ep_return += buf_reward_[t];
        }
        // normalise advantages over on-policy steps
        double mu = 0, cnt = 0;
        for (int t = 0; t < N; ++t) if (buf_valid_[t] > 0) mu += adv[t], cnt += 1;
        mu /= std::max(cnt, 1.0);
        double var = 0;
        for (int t = 0; t < N; ++t) if (buf_valid_[t] > 0) var += (adv[t] - mu) * (adv[t] - mu);
        float sd = (float)std::sqrt(var / std::max(cnt, 1.0) + 1e-8);
        for (int t = 0; t < N; ++t) adv[t] = (buf_valid_[t] > 0) ? (float)((adv[t] - mu) / sd) : 0.0f;

        // ---- tensors ----
        const int off = (int)ctx_tokens_.size();                  // tokens that precede the rollout
        std::vector<torch::Tensor> all(ctx_tokens_.begin(), ctx_tokens_.end());
        all.insert(all.end(), buf_tokens_.begin(), buf_tokens_.end());
        auto Tok  = torch::stack(all, 0);                         // [off+N, token_dim]
        auto Mask = torch::stack(buf_mask_, 0);                   // [N, 7] bool
        auto Act  = torch::tensor(buf_action_, torch::kLong);     // [N]
        auto OldP = torch::tensor(buf_logp_);                     // [N]
        auto Adv  = torch::tensor(adv);
        auto Ret  = torch::tensor(ret);
        auto Valid= torch::tensor(buf_valid_);

        // ---- group frames by window length (only the first frames of a game have L < 31) ----
        std::map<int, std::vector<int64_t>> groups;
        for (int t = 0; t < N; ++t) {
            int e = off + t, s = std::max(0, e - (WINDOW - 1));
            groups[e - s + 1].push_back(t);
        }

        std::mt19937 rng(std::random_device{}());
        double sum_pl = 0, sum_vl = 0, sum_ent = 0, sum_kl = 0, sum_clipfrac = 0;
        int n_mb = 0;
        bool stop = false;
        int epochs_run = 0;

        for (int ep = 0; ep < EPOCHS && !stop; ++ep) {
            std::vector<std::pair<int, std::vector<int64_t>>> mbs;
            for (auto &g : groups) {
                auto idx = g.second;
                std::shuffle(idx.begin(), idx.end(), rng);
                for (size_t i = 0; i < idx.size(); i += MINIBATCH)
                    mbs.push_back({g.first, std::vector<int64_t>(idx.begin() + i,
                                   idx.begin() + std::min(idx.size(), i + (size_t)MINIBATCH))});
            }
            std::shuffle(mbs.begin(), mbs.end(), rng);
            ++epochs_run;

            for (auto &mb : mbs) {
                const int L = mb.first;
                auto idx   = torch::tensor(mb.second, torch::kLong);          // [B]
                const int64_t B = idx.size(0);
                auto ends   = idx + off;
                auto starts = ends - (L - 1);
                auto gidx   = (starts.unsqueeze(1) + torch::arange(L, torch::kLong).unsqueeze(0)).reshape({-1});
                auto windows = Tok.index_select(0, gidx).view({B, L, -1});    // [B, L, token_dim]

                auto lf = model_->forward_window(windows);
                auto logits = lf.first, feat = lf.second;

                auto m_b   = Mask.index_select(0, idx);
                auto masked = logits.masked_fill(torch::logical_not(m_b), -1e9);
                auto logp_all = torch::log_softmax(masked, -1);               // [B, 7]
                auto a_b   = Act.index_select(0, idx);
                auto newp  = logp_all.gather(1, a_b.unsqueeze(1)).squeeze(1); // [B]
                auto oldp  = OldP.index_select(0, idx);
                auto adv_b = Adv.index_select(0, idx);
                auto w_b   = Valid.index_select(0, idx);
                auto wsum  = w_b.sum().clamp_min(1.0);

                auto ratio = torch::exp(newp - oldp);
                auto surr1 = ratio * adv_b;
                auto surr2 = torch::clamp(ratio, 1.0f - CLIP, 1.0f + CLIP) * adv_b;
                auto pol_loss = -(torch::min(surr1, surr2) * w_b).sum() / wsum;

                auto entropy = -(logp_all.exp() * logp_all).sum(-1);          // masked actions give 0
                auto ent = (entropy * w_b).sum() / wsum;

                auto v_pred = value_->forward(feat.detach());                 // critic sees detached feature
                auto v_loss = torch::smooth_l1_loss(v_pred, Ret.index_select(0, idx));

                float kl = ((oldp - newp).detach() * w_b).sum().item<float>() / wsum.item<float>();
                if (!warm && kl > 1.5f * TARGET_KL) { stop = true; break; }   // policy moved far enough

                opt_policy_->zero_grad();
                opt_value_->zero_grad();
                torch::Tensor loss = VF_COEF * v_loss;
                if (!warm) loss = loss + pol_loss - ENT_COEF * ent;
                loss.backward();
                if (!warm) {
                    torch::nn::utils::clip_grad_norm_(policy_params_, MAX_GRAD_NORM);
                    opt_policy_->step();
                }
                torch::nn::utils::clip_grad_norm_(value_->parameters(), MAX_GRAD_NORM);
                opt_value_->step();

                sum_pl += pol_loss.item<float>();
                sum_vl += v_loss.item<float>();
                sum_ent += ent.item<float>();
                sum_kl += kl;
                sum_clipfrac += (((ratio - 1.0f).abs() > CLIP).to(torch::kFloat32) * w_b).sum().item<float>() / wsum.item<float>();
                ++n_mb;
            }
        }
        n_mb = std::max(n_mb, 1);

        int n_valid = 0;
        for (int t = 0; t < N; ++t) n_valid += buf_valid_[t] > 0;

        ++rollouts_;
        log("PPO #" + std::to_string(rollouts_) + (warm ? " [critic warm-up]" : "")
            + ": policy_loss=" + fmt(sum_pl / n_mb) + ", value_loss=" + fmt(sum_vl / n_mb)
            + ", entropy=" + fmt(sum_ent / n_mb) + ", approx_kl=" + fmt(sum_kl / n_mb)
            + ", clipfrac=" + fmt(sum_clipfrac / n_mb)
            + ", epochs=" + std::to_string(epochs_run)
            + ", rollout_return=" + fmt(ep_return)
            + ", on_policy_steps=" + std::to_string(n_valid) + "/" + std::to_string(N)
            + ", time(s)=" + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - t0).count()));

        save_checkpoint();

        // next rollout starts with the last 30 tokens as context (identical to what inference sees)
        ctx_tokens_.assign(win_.begin(), win_.end());
        buf_tokens_.clear(); buf_mask_.clear(); buf_action_.clear();
        buf_logp_.clear(); buf_value_.clear(); buf_valid_.clear(); buf_reward_.clear();
        train_pending_ = false;
        is_training_ = false;
        std::cout << "done!" << std::endl;
    }

    // ================================================================
    //  checkpoint (atomic: write .tmp then rename)
    // ================================================================
    template <typename Obj>
    void save_atomic(Obj &obj, const std::string &name) {
        const std::string path = model_dir_ + "/" + name, tmp = path + ".tmp";
        torch::save(obj, tmp);
        std::filesystem::rename(tmp, path);
    }

    void save_checkpoint() {
        try {
            save_atomic(model_, "model.pt");
            save_atomic(value_, "value.pt");
            if (opt_policy_) save_atomic(*opt_policy_, "policy_opt.pt");
            if (opt_value_)  save_atomic(*opt_value_,  "value_opt.pt");
            std::ofstream f(model_dir_ + "/ppo_state.txt");
            f << rollouts_ << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "[bot-ppo-fap] checkpoint save failed: " << e.what() << std::endl;
        }
    }

    // ================================================================
    //  misc
    // ================================================================
    template<typename T>
    void log(const T& msg) {
        if (log_file_.is_open()) { log_file_ << msg << std::endl; log_file_.flush(); }
    }
    static std::string fmt(double v) { return std::to_string(v); }

    int64_t param_count() {
        int64_t n = 0;
        for (const auto &p : model_->parameters()) n += p.numel();
        return n;
    }

    // ---------------- members ----------------
    bool training_;
    int  T_;
    std::string model_dir_;

    PlayerPolicyNet model_{nullptr};
    ValueNet        value_{nullptr};
    std::unique_ptr<torch::optim::Adam> opt_policy_, opt_value_;
    std::vector<torch::Tensor> policy_params_;

    torch::Tensor prev_action_;
    std::deque<torch::Tensor> win_;            // last <=30 committed tokens (inference window)
    std::vector<torch::Tensor> ctx_tokens_;    // tokens that precede the current rollout (for exact replay)

    Step cur_;
    bool cur_valid_ = false, flip_ = false, train_pending_ = false, is_training_ = false;
    bool awaiting_reward_ = false, have_stats_ = false;
    float prev_kills_ = 0, prev_hp_ = 0;
    int  rollouts_ = 0;

    // rollout buffer
    std::vector<torch::Tensor> buf_tokens_, buf_mask_;
    std::vector<int64_t> buf_action_;
    std::vector<float> buf_logp_, buf_value_, buf_valid_, buf_reward_;

    // stats (same fields as the bc-fap log)
    int failures_[3] = {}, overall_failures_ = 0, total_actions_ = 0;
    int success_[3] = {}, overall_success_ = 0;

    std::ofstream log_file_;
};

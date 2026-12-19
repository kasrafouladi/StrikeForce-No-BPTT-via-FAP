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

#include "Modules.hpp"          // PlayerPolicyNet, ValueNet, TORCH_MODULE etc.
#include <sstream>
#include <iomanip>
#include <ctime>

const std::string bot_code = "bot-ppo-fap", backup_path = "bots/bot-ppo-fap/backup";

// MASK1:
std::tuple<int, int, int> bc_inference(torch::Tensor logits, torch::Tensor state,
                                        float* mask_out = nullptr, bool* forced_out = nullptr) { //+xeawsd
    auto d = state.sizes();
    auto logits_clone = logits.clone().detach();
    auto probs = torch::softmax(logits_clone, -1);
    int raw_argmax = probs.argmax().item<int>();

    int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1}, dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};

    int failure_type = -1; // -1: no failure, 0: wall collision, 1: adjacne enemies, 2: flank enemies
    int success_type = -1;
    int not_failed = false;

    for (int i = 0; i < 4; ++i) {
        auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
        for (int j = 0; j < 3; ++j)
            if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                if (w != 0) {
                    if(raw_argmax == 1)
                        failure_type = -1, success_type = 1, not_failed = true;
                    if (raw_argmax != 1 && !not_failed)
                        failure_type = 1;
                }
    }

    if (failure_type == -1)
        for (int i = 0; i < 4; ++i) {
           auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
            for (int j = 0; j < 3; ++j)
                if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                    if (!w) {
                        if(raw_argmax == 2)
                            failure_type = -1, success_type = 2, not_failed = true;
                        if (raw_argmax != 2 && !not_failed)
                            failure_type = 2;
                    }
        }

    
    if (failure_type == -1) {
        bool happened = false;
        for (int i = 0; i < 4; ++i)
            if (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0){
                if(raw_argmax == 3 + i)
                    failure_type = 0;
                happened = true;
            }
        if (failure_type == -1 && happened && success_type == -1)
            success_type = 0;
    }

    probs[0][0] *= 0;
    probs[0][1] *= 0; // this line is optional (trade off consistancy vs kill-rate) [1]
    int c = 0;
    for (int i = 0; i < 4; ++i) {
        auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
        for (int j = 0; j < 3; ++j)
            if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0) {
                if (w != 0) {
                    if (forced_out) *forced_out = true;   // forced shot, no sampling
                    return {1, failure_type, success_type};
                }
                c = 1;
            }
    }
    probs[0][2] *= c; // this line is optional (trade off consistancy vs kill-rate) [1.1]
    for (int i = 0; i < 4; ++i)
        if (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0)
                probs[0][3 + i] *= 0;
    if (mask_out) {                                // the same mask as above, as 0/1 weights
        mask_out[0] = 0.f; mask_out[1] = 0.f; mask_out[2] = (float)c;
        for (int i = 0; i < 4; ++i)
            mask_out[3 + i] = (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0) ? 0.f : 1.f;
    }
    probs = probs / probs.sum();
    return {probs.argmax().item<int>(), failure_type, success_type};
}

class Agent {
public:
    Agent(bool training = true,
          int T = 1054,
          const std::string &model_dir = backup_path)
        : training_(training),
          T_(T),
          model_dir_(model_dir)
    {
        prev_action_ = torch::tensor({5}, torch::kLong);
        auto ar = torch::arange(31, torch::kFloat32);
        manh_ = (ar.view({-1, 1}) - 15).abs()
              + (ar.view({1, -1}) - 15).abs();
        // 1. Load model
        model_ = PlayerPolicyNet();
        value_ = ValueNet();
        
        if (!model_dir_.empty()) {
            if (std::filesystem::exists(model_dir_)) {
                if (std::filesystem::exists(model_dir_ + "/model.pt"))
                    torch::load(model_, model_dir_ + "/model.pt");
                if (std::filesystem::exists(model_dir_ + "/value.pt"))
                    torch::load(value_, model_dir_ + "/value.pt");
                 log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);
            } else {
                std::filesystem::create_directories(model_dir_);
                log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);
            }
        }

        model_->to(torch::kCPU);
        value_->to(torch::kCPU);

        std::vector<torch::Tensor> params;
        for (auto& p : model_->parameters()) params.push_back(p);
        for (auto& p : value_->parameters()) params.push_back(p);
        optimizer_ = std::make_unique<torch::optim::AdamW>(
        params, torch::optim::AdamWOptions(1e-3).weight_decay(1e-4));
        
        if (!model_dir_.empty() && std::filesystem::exists(model_dir_ + "/optimizer.pt"))
            torch::load(*optimizer_, model_dir_ + "/optimizer.pt");
        
        log("=========\nAgent parameters: " + std::to_string(param_count()));
        
        log("Training       : " + std::to_string(training_));
        log("T              : " + std::to_string(T_));
        log("PPO            : epochs=" + std::to_string(ppo_epochs_) + " clip=" + std::to_string(clip_eps_) +
            " gae_lambda=" + std::to_string(lambda_) + " ent_coef=" + std::to_string(ent_coef_) +
            " max_grad_norm=" + std::to_string(max_grad_norm_));
        log("Model path     : " + model_dir_ + "/model.pt");
        log("Dataset dir    : " + dataset_dir_);
        log("Next episode   : " + std::to_string(episode_count_));
        
        // always eval – no training gradients needed
        auto dummy = torch::zeros({1, num_channels_, grid_size_, grid_size_});
        model_->forward(dummy, prev_action_);
        model_->reset_memory();
        
        freq_ = torch::zeros({num_actions_});
    }

    ~Agent() {
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Total Actions        : " + std::to_string(total_actions));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Failures     : " + std::to_string(overalls_failures));
        log("Wall Collisions   (-): " + std::to_string(failures[0]));
        log("Adjancent Enemies (-): " + std::to_string(failures[1]));
        log("Flanking Enemies  (-): " + std::to_string(failures[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Success      : " + std::to_string(overalls_success));
        log("Wall Collisions   (+): " + std::to_string(success[0]));
        log("Adjancent Enemies (+): " + std::to_string(success[1]));
        log("Flanking Enemies  (+): " + std::to_string(success[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log_file_.close();
    }

    // ---------------------------------------------------------------
    //  predict – called every environment step
    // ---------------------------------------------------------------
    int predict(const std::vector<float>& obs) {
        auto state = torch::tensor(obs, torch::kFloat32).view({1, num_channels_, grid_size_, grid_size_});
        if (training_ && have_prev_ && !episode_rewards_.empty()) {
            episode_rewards_.back() = shaped_reward(prev_state_, state);
            episode_dones_.back() = (cell(state, 18, 15, 15) <= 0);      // player died on this transition
        }

        // Store state for the rollout
        if (training_)
            episode_states_.push_back(state.clone());

        {
            torch::NoGradGuard no_grad;
            auto out = model_->forward(state, prev_action_);
            auto logits = out[1];                     // [1, num_actions_]

            float mk[7] = {1, 1, 1, 1, 1, 1, 1};
            bool forced = false;
            auto res = bc_inference(logits, state, mk, &forced);
            int action = std::get<0>(res), failure_type = std::get<1>(res), success_type = std::get<2>(res);
            int exec_fail = failure_type, exec_succ = success_type;

            if (training_) {
                float ms = 0;
                for (int k = 0; k < 7; ++k) ms += mk[k];
                if (ms == 0) for (int k = 0; k < 7; ++k) mk[k] = 1;       // degenerate mask -> no masking
                auto mask_t = torch::from_blob(mk, {1, 7}, torch::kFloat32).clone();
                auto lp = torch::log_softmax(logits.masked_fill(mask_t == 0, -1e9), -1);   // behaviour policy
                if (!forced)
                    action = torch::multinomial(lp.exp()[0], 1).item<int>();             // PPO needs a sampled action
                for (int k = 0; k < 7; ++k) {
                    last_mask_[k] = mk[k];
                    last_logp_[k] = lp[0][k].item<float>();
                }
                last_forced_ = forced;
                last_pick_ = action;
                last_value_ = value_->forward(out[2], out[3]).back().item<float>();
                auto onehot = torch::full({1, 7}, -1e9f);
                onehot[0][action] = 0.f;
                // Evaluate the action using the behavior cloning inference     
                auto ex = bc_inference(onehot, state);
                exec_fail = std::get<1>(ex); exec_succ = std::get<2>(ex);

            }

            if (failure_type != -1)
                ++failures[failure_type], ++overalls_failures;
            if (success_type != -1)
                ++success[success_type], ++overalls_success;
            ++total_actions;
            if (training_ && total_actions % 100 == 0)
                log("steps=" + std::to_string(total_actions) + " | rollout " + std::to_string(episode_actions_.size()) + "/" + std::to_string(T_));

            prev_state_ = state.clone(); have_prev_ = true;
            prev_fail_ = exec_fail; prev_succ_ = exec_succ; prev_pick_ = action;

            return action;
        }
    }

    // ---------------------------------------------------------------
    //  update – called after the action is actually executed
    // ---------------------------------------------------------------
    void update(int action, bool imitate) {
        
        if(action < 0 || num_actions_ <= action)
            action = 0;
        
        // Update RNN state for next step (always needed)
        prev_action_ = torch::tensor({action}, torch::kLong);

        freq_[action] += 1;

        if (training_) {
            episode_rewards_.push_back(0); // RewardShaping is needed
            episode_dones_.push_back(false);
            episode_actions_.push_back(action);
            episode_logp_.push_back(last_logp_[action]);
            episode_values_.push_back(last_value_);
            // forced shots and actions that were not sampled by us (manual control) carry no policy gradient
            episode_forced_.push_back(last_forced_ || action != last_pick_);
            episode_masks_.push_back(std::vector<float>(last_mask_, last_mask_ + 7));
            // When the buffer fills up to T_, a full episode is complete
            if (episode_actions_.size() == (size_t)T_) {
                train(false);
                cnt_warm_up_ = 0;
                warmup_finished_ = false;
            }
        }
    }

    // ---------------------------------------------------------------
    //  is_manual – tells the environment whether to listen to human input
    // ---------------------------------------------------------------
    bool is_manual() {return flip_; }

    bool flip() {flip_ ^= 1; return true;}

    bool in_training() { return training_; }

    // called by the environment when the battle is over: learn from the (shorter) rollout
    void end_episode() {
        if (!training_ || episode_actions_.empty()) return;
        if ((int)episode_actions_.size() >= min_train_steps_)
            train(true);
        else {
            log("Battle ended after " + std::to_string(episode_actions_.size()) + " steps (< " +
                std::to_string(min_train_steps_) + "): rollout skipped");
            reset_rollout();
        }
    }

private:
    void append_csv(const std::string& name, const std::string& header, const std::string& row) {
    const std::string path = model_dir_ + "/" + name;
    std::error_code ec;
    bool need = !fs::exists(path, ec) || fs::file_size(path, ec) == 0;
    std::ofstream f(path, std::ios::app);
    if (!f.is_open()) return;
    if (need) f << header << '\n';
    f << row << '\n';
    }

    void train(bool terminal) {
        const int64_t H = PlayerPolicyNetImpl::PRED_HEADS;
        const int64_t n = (int64_t)episode_actions_.size();
        if (terminal) episode_dones_[n - 1] = true;          // the battle is over after the last action
        // full rollout: last step has no reward yet, it only bootstraps; finished battle: every step counts
        const int64_t N = terminal ? n : n - 1;

        // ---- GAE ----
        std::vector<double> adv(N), ret(N);
        double gae = 0;
        for (int64_t t = N - 1; t >= 0; --t) {
            double nonterm = episode_dones_[t] ? 0.0 : 1.0;
            double next_v = (t + 1 < n) ? episode_values_[t + 1] : 0.0;
            double delta = episode_rewards_[t] + gamma_ * next_v * nonterm - episode_values_[t];
            gae = delta + gamma_ * lambda_ * nonterm * gae;
            adv[t] = gae;
            ret[t] = gae + episode_values_[t];
        }
        // advantage normalisation over the steps that really carry a policy gradient
        double am = 0, av = 0; int64_t cnt = 0;
        for (int64_t t = 0; t < N; ++t) if (!episode_forced_[t]) am += adv[t], ++cnt;
        if (cnt > 1) {
            am /= cnt;
            for (int64_t t = 0; t < N; ++t) if (!episode_forced_[t]) av += (adv[t] - am) * (adv[t] - am);
            double as = std::sqrt(av / (cnt - 1)) + 1e-8;
            for (int64_t t = 0; t < N; ++t) adv[t] = (adv[t] - am) / as;
        }

        double sum = 0, pw = 1;
        for (int64_t i = 0; i < H; ++i) sum += pw, pw *= gamma_fap_;

        std::vector<torch::Tensor> all_params;
        for (auto& p : model_->parameters()) all_params.push_back(p);
        for (auto& p : value_->parameters()) all_params.push_back(p);

        double st_loss = 0, st_pl = 0, st_vl = 0, st_ent = 0, st_kl = 0, st_clip = 0;
        int epochs_run = 0;

        for (int ep = 0; ep < ppo_epochs_; ++ep) {
            model_->reset_memory();
            optimizer_->zero_grad();
            auto prev_action = torch::tensor({5}, torch::kLong);

            double e_loss = 0, e_pl = 0, e_vl = 0, e_ent = 0, e_kl = 0, e_clip = 0;
            int64_t n_pol = 0;

            for (int64_t t = 0; t < N; ++t) {
                auto out    = model_->forward(episode_states_[t], prev_action);
                auto logits = out[1];

                auto values = value_->forward(out[2], out[3]);
                auto V      = values.back().squeeze();
                auto ret_t  = torch::tensor((float)ret[t], torch::kFloat32);

                torch::Tensor policy_loss = torch::zeros({});
                if (!episode_forced_[t]) {
                    auto mask_t = torch::tensor(episode_masks_[t], torch::kFloat32).view({1, 7});
                    auto lp     = torch::log_softmax(logits.masked_fill(mask_t == 0, -1e9), -1);
                    auto logp_a = lp[0][episode_actions_[t]];
                    auto ratio  = torch::exp(logp_a - (float)episode_logp_[t]);
                    float a_t   = (float)adv[t];
                    auto surr1  = ratio * a_t;
                    auto surr2  = torch::clamp(ratio, 1.0 - clip_eps_, 1.0 + clip_eps_) * a_t;
                    auto entropy = -(lp.exp() * lp).sum();
                    policy_loss = -torch::min(surr1, surr2) - ent_coef_ * entropy;

                    double r = ratio.item<double>();
                    e_kl   += (r - 1.0) - std::log(std::max(r, 1e-12));
                    e_clip += (std::abs(r - 1.0) > clip_eps_) ? 1.0 : 0.0;
                    e_ent  += entropy.item<double>();
                    e_pl   += policy_loss.item<double>();
                    ++n_pol;
                }

                auto value_loss = (V - ret_t).pow(2);

                // future-action-prediction heads (auxiliary, same form as before)
                if (t + H <= N)
                    for (int64_t i = 0; i < H; ++i) {
                        int64_t ti = t + i;
                        double w = std::pow(gamma_fap_, (double)i) / sum;

                        auto Vi    = values[i].squeeze();
                        auto ret_i = torch::tensor((float)ret[ti], torch::kFloat32);
                        value_loss = value_loss + (float)w * (Vi - ret_i).pow(2);

                        if (!episode_forced_[ti]) {
                            auto logits_i = out[0][0][i].unsqueeze(0);        // [1, N_ACTIONS]
                            auto logp_i   = torch::log_softmax(logits_i, -1)[0][episode_actions_[ti]];
                            policy_loss   = policy_loss + (float)w * (-logp_i * (float)adv[ti]);
                        }
                    }

                auto loss = policy_loss + vf_coef_ * value_loss;
                loss.backward();
                e_loss += loss.item<double>();
                e_vl   += value_loss.item<double>();

                prev_action = torch::tensor({episode_actions_[t]}, torch::kLong);
            }

            for (auto& p : all_params)
                if (p.grad().defined()) p.grad().mul_(1.0 / N);
            torch::nn::utils::clip_grad_norm_(all_params, max_grad_norm_);
            optimizer_->step();
            ++epochs_run;

            double dn = (double)std::max<int64_t>(1, n_pol);
            st_loss = e_loss / N; st_vl = e_vl / N;
            st_pl = e_pl / dn; st_ent = e_ent / dn; st_kl = e_kl / dn; st_clip = e_clip / dn;

            { std::ostringstream r; r << std::setprecision(8) << episode_count_ << ',' << ep << ','
            << st_loss << ',' << st_pl << ',' << st_vl << ',' << st_ent << ',' << st_kl << ',' << st_clip;
            append_csv("epoch_log.csv", "episode,ppo_epoch,loss,policy,value,entropy,kl,clipfrac", r.str()); }

            if (st_kl > kl_stop_) break;          // policy already moved far enough from the behaviour policy
        }

        // save checkpoint
        try {
            torch::save(model_,     model_dir_ + "/model.pt");
            torch::save(value_,     model_dir_ + "/value.pt");
            torch::save(*optimizer_, model_dir_ + "/optimizer.pt");
        } catch (const std::exception& e) { log(std::string("save failed: ") + e.what()); }

        double mean_r = 0;
        for (int64_t t = 0; t < N; ++t) mean_r += episode_rewards_[t];
        mean_r /= N;
        { std::ostringstream r; r << std::setprecision(8) << episode_count_ << ',' << n << ',' << (terminal?1:0) << ','
            << epochs_run << ',' << st_loss << ',' << st_pl << ',' << st_vl << ',' << st_ent << ','
            << st_kl << ',' << st_clip << ',' << mean_r << ',' << (N - cnt);
             append_csv("training_log.csv","episode,steps,terminal,ppo_epochs_run,loss,policy,value,entropy,kl,clipfrac,mean_reward,forced", r.str()); 
        }


        log("Episode " + std::to_string(episode_count_) +
            " | steps=" + std::to_string(n) + (terminal ? " (battle end)" : "") +
            " | epochs=" + std::to_string(epochs_run) +
            " | loss=" + std::to_string(st_loss) +
            " | policy=" + std::to_string(st_pl) +
            " | value=" + std::to_string(st_vl) +
            " | entropy=" + std::to_string(st_ent) +
            " | kl=" + std::to_string(st_kl) +
            " | clipfrac=" + std::to_string(st_clip) +
            " | mean_reward=" + std::to_string(mean_r) +
            " | forced=" + std::to_string(N - cnt));

        log("Episode metadata:\nfrequency:");
        log(freq_ / (double)n);
        freq_ = torch::zeros({num_actions_});

        episode_count_++;
        reset_rollout();
        std::cout << "Episode passed!" << std::endl;
    }

    void reset_rollout() {
        freq_ = torch::zeros({num_actions_});
        have_prev_ = false;
        episode_states_.clear();
        episode_actions_.clear();
        episode_rewards_.clear();
        episode_dones_.clear();
        episode_logp_.clear();
        episode_values_.clear();
        episode_forced_.clear();
        episode_masks_.clear();
        model_->reset_memory();
        prev_action_ = torch::tensor({5}, torch::kLong);   // same start state as the first step of a rollout
    }
    // ---------- reward shaping ----------
    static constexpr float W_KILL = 1.0f, W_DEATH = -1.0f, W_HP = 1.0f,
                       W_APPROACH = 0.5f, W_AIM = 0.3f,
                       W_SHOT_OK = 0.05f, W_SHOT_BAD = -0.05f,
                       R_VIEW = 15.f, R_FIRE = 8.f;
    static constexpr float W_FAIL[3] = {-0.05f, -0.2f, -0.1f};   // wall, adjacent, flank
    static constexpr float W_SUCC[3] = { 0.00f,  0.2f,  0.1f};

    torch::Tensor manh_, prev_state_;
    bool have_prev_ = false;
    int prev_fail_ = -1, prev_succ_ = -1, prev_pick_ = 0;

    float cell(const torch::Tensor& s, int c, int i, int j) { return s[0][c][i][j].item<float>(); }

    float nearest_target(const torch::Tensor& s) {              // ch8 = enemy, ch10 = zombie
    auto m = (s[0][8] + s[0][10]) > 0.5;
    if (!m.any().item<bool>()) return R_VIEW;
    return std::min(R_VIEW, manh_.masked_select(m).min().item<float>());
    }

    float aimed(const torch::Tensor& s) {                       // facing an enemy in line of fire
    static const int dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};   // same as bc_inference
    for (int d = 0; d < 4; ++d) {
        if (cell(s, 20 + d, 15, 15) == 0) continue;
        for (int k = 1; k <= (int)R_FIRE; ++k) {
            int i = 15 + k * dx[d], j = 15 + k * dy[d];
            if (i < 0 || j < 0 || i > 30 || j > 30 || cell(s, 2, i, j) > 0.5f) break;
            if (cell(s, 8, i, j) > 0.5f || cell(s, 10, i, j) > 0.5f) return 1.f;
        }
    }
    return 0.f;
    }

    float shaped_reward(const torch::Tensor& s0, const torch::Tensor& s1) {
    float hp0 = cell(s0, 18, 15, 15), hp1 = cell(s1, 18, 15, 15);
    if (hp0 <= 0) return 0.f;                                // dead / respawning
    float r = 0.f;
    r += W_KILL * std::max(0.f, (cell(s1, 11, 15, 15) - cell(s0, 11, 15, 15)) * 20.f);
    r += W_HP * std::clamp(hp1 - hp0, -0.5f, 0.5f);
    if (hp1 <= 0) r += W_DEATH;
    float g = (float)gamma_;
    r += W_APPROACH * (g * (-nearest_target(s1) / R_VIEW) - (-nearest_target(s0) / R_VIEW));
    float a0 = aimed(s0), a1 = aimed(s1);
    r += W_AIM * (g * a1 - a0);
    if (prev_pick_ == 1) r += a0 ? W_SHOT_OK : W_SHOT_BAD;   // action 'x'
    if (prev_fail_ >= 0) r += W_FAIL[prev_fail_];
    if (prev_succ_ >= 0) r += W_SUCC[prev_succ_];
    return std::clamp(r, -2.f, 2.f);
    }
    
    // ---------------------------------------------------------------
    //  logging helper
    // ---------------------------------------------------------------
    template<typename T>
    void log(const T& msg) {
        if (log_file_.is_open()) {
            log_file_ << msg << std::endl;
            log_file_.flush();
        }
    }

    int64_t param_count() {
        int64_t n = 0;
        for (const auto& p : model_->parameters())
            n += p.numel();
        for (const auto& p : value_->parameters())
            n += p.numel();
        return n;
    }

    // ---------------------------------------------------------------
    //  member variables
    // ---------------------------------------------------------------
    bool training_;
    bool warmup_finished_ = false, flip_ = false;
    int T_;
    int cnt_ = 0, cnt_warm_up_ = 0;
    static constexpr int T_initial_ = 512, T_warm_up_ = 128;
    static constexpr int num_actions_ = 7, num_channels_ = 32, grid_size_ = 31;

    int failures[3] = {}, overalls_failures = 0, total_actions = 0;
    int success[3] = {}, overalls_success = 0;

    double gamma_ = 0.9, gamma_fap_ = 0.9;
    // PPO hyper-parameters
    double lambda_ = 0.95, clip_eps_ = 0.2, ent_coef_ = 0.01, vf_coef_ = 0.5,
           max_grad_norm_ = 0.5, kl_stop_ = 0.05;
    int ppo_epochs_ = 3, min_train_steps_ = 64;

    std::string model_dir_, dataset_dir_;

    PlayerPolicyNet model_{nullptr};
    ValueNet value_{nullptr};
    std::unique_ptr<torch::optim::AdamW> optimizer_{nullptr};


    torch::Tensor prev_action_, freq_;
    std::vector<torch::Tensor> episode_states_;   // raw observations [1,C,H,W] each step
    std::vector<double> episode_rewards_;
    std::vector<int> episode_actions_;
    // PPO rollout data (one entry per step, filled in predict()/update())
    std::vector<double> episode_logp_, episode_values_;
    std::vector<char> episode_dones_, episode_forced_;
    std::vector<std::vector<float>> episode_masks_;
    float last_mask_[7] = {1, 1, 1, 1, 1, 1, 1}, last_logp_[7] = {};
    float last_value_ = 0.f;
    bool last_forced_ = false;
    int last_pick_ = 0;

    int episode_count_ = 0;
    std::ofstream log_file_;
};


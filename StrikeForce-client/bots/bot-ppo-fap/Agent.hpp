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

#include <cmath>
#include <ctime>
#include <iomanip>
#include <memory>
#include <sstream>
#include <system_error>

const std::string bot_code = "bot-ppo-fap", backup_path = "bots/bot-ppo-fap/backup";

// ----------------------------------------------------------------------
//  classify_action: judges ONE action against the rules of the game.
//    failure_type: -1 none, 0 wall collision, 1 adjacent enemy not shot, 2 flank enemy not turned to
//    success_type: -1 none, 0 wall avoided, 1 adjacent enemy shot, 2 flank enemy turned to
//  (this is exactly the logic that used to live inline in bc_inference, but it can now be
//   asked about any action - e.g. the action that was REALLY executed after sampling)
// ----------------------------------------------------------------------
std::pair<int, int> classify_action(const torch::Tensor& state, int act) {
    auto d = state.sizes();
    int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1}, dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};

    int failure_type = -1; // -1: no failure, 0: wall collision, 1: adjacne enemies, 2: flank enemies
    int success_type = -1;
    bool not_failed = false;

    for (int i = 0; i < 4; ++i) {
        auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
        for (int j = 0; j < 3; ++j)
            if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                if (w != 0) {
                    if (act == 1)
                        failure_type = -1, success_type = 1, not_failed = true;
                    if (act != 1 && !not_failed)
                        failure_type = 1;
                }
    }

    if (failure_type == -1)
        for (int i = 0; i < 4; ++i) {
            auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
            for (int j = 0; j < 3; ++j)
                if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                    if (!w) {
                        if (act == 2)
                            failure_type = -1, success_type = 2, not_failed = true;
                        if (act != 2 && !not_failed)
                            failure_type = 2;
                    }
        }

    if (failure_type == -1) {
        bool happened = false;
        for (int i = 0; i < 4; ++i)
            if (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0) {
                if (act == 3 + i)
                    failure_type = 0;
                happened = true;
            }
        if (failure_type == -1 && happened && success_type == -1)
            success_type = 0;
    }
    return {failure_type, success_type};
}

// MASK1:
std::tuple<int, int, int> bc_inference(torch::Tensor logits, torch::Tensor state,
                                        float* mask_out = nullptr, bool* forced_out = nullptr) { //+xeawsd
    auto d = state.sizes();
    auto logits_clone = logits.clone().detach();
    auto probs = torch::softmax(logits_clone, -1);
    int raw_argmax = probs.argmax().item<int>();

    int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1}, dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};

    // statistics of the RAW network choice (kept for monitoring the network itself)
    auto fs = classify_action(state, raw_argmax);
    int failure_type = fs.first, success_type = fs.second;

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
    float psum = probs.sum().item<float>();
    if (psum > 0.f)                                // every action masked -> keep raw probabilities (no 0/0 = NaN)
        probs = probs / psum;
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
            } else {
                std::filesystem::create_directories(model_dir_);
            }
            log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);
            load_progress();      // episode counter / total steps survive restarts (read from training_log.csv)
        }

        model_->to(torch::kCPU);
        value_->to(torch::kCPU);

        std::vector<torch::Tensor> params;
        for (auto& p : model_->parameters()) params.push_back(p);
        for (auto& p : value_->parameters()) params.push_back(p);
        optimizer_ = std::make_unique<torch::optim::AdamW>(
        params, torch::optim::AdamWOptions(1e-3).weight_decay(1e-4));
        
        if (!model_dir_.empty() && std::filesystem::exists(model_dir_ + "/optimizer.pt")) {
            try { torch::load(*optimizer_, model_dir_ + "/optimizer.pt"); }
            catch (const std::exception& e) { log(std::string("[WARN] optimizer.pt could not be loaded, starting fresh: ") + e.what()); }
        }
        
        log("=========\nAgent parameters: " + std::to_string(param_count()));
        
        log("Training       : " + std::to_string(training_));
        log("T              : " + std::to_string(T_));
        log("PPO            : epochs=" + std::to_string(ppo_epochs_) + " clip=" + std::to_string(clip_eps_) +
            " gae_lambda=" + std::to_string(lambda_) + " ent_coef=" + std::to_string(ent_coef_) +
            " max_grad_norm=" + std::to_string(max_grad_norm_));
        log("Model path     : " + model_dir_ + "/model.pt");
        log("Next episode   : " + std::to_string(episode_count_));
        
        // always eval – no training gradients needed
        {
            torch::NoGradGuard no_grad;
            auto dummy = torch::zeros({1, num_channels_, grid_size_, grid_size_});
            model_->forward(dummy, prev_action_);
            model_->reset_memory();
        }
        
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
        if (training_) {
            // a previous predict() that never received its update() would shift states against actions: drop it
            if (episode_states_.size() > episode_actions_.size()) {
                episode_states_.pop_back();
                episode_prev_.pop_back();
            }
            if (have_prev_ && !episode_rewards_.empty()) {
                episode_rewards_.back() = shaped_reward(prev_state_, state);
                episode_dones_.back() = (cell(state, 18, 15, 15) <= 0);      // player died on this transition
            }
            // Store state (and the action that preceded it) for the rollout replay
            episode_states_.push_back(state.clone());
            episode_prev_.push_back((int)prev_action_.item<int64_t>());
        }

        int action = 0, failure_type = -1, success_type = -1;
        int exec_fail = -1, exec_succ = -1;
        {
            torch::NoGradGuard no_grad;
            auto out = model_->forward(state, prev_action_);
            auto logits = out[1];                     // [1, num_actions_]

            float mk[7] = {1, 1, 1, 1, 1, 1, 1};
            bool forced = false;
            auto res = bc_inference(logits, state, mk, &forced);
            action = std::get<0>(res); failure_type = std::get<1>(res); success_type = std::get<2>(res);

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
                // reward shaping must judge the action that is REALLY executed, not the greedy one
                auto ex = classify_action(state, action);
                exec_fail = ex.first; exec_succ = ex.second;
            } else {
                exec_fail = failure_type; exec_succ = success_type;
            }
        }

        // monitoring statistics of the raw network choice
        if (failure_type != -1) {
            ++failures[failure_type], ++overalls_failures;
            if (training_) ++roll_fail_[failure_type];
        }
        if (success_type != -1) {
            ++success[success_type], ++overalls_success;
            if (training_) ++roll_succ_[success_type];
        }
        ++total_actions;
        if (training_ && total_actions % 100 == 0)
            log("steps=" + std::to_string(total_actions) + " | rollout " + std::to_string(episode_actions_.size()) + "/" + std::to_string(T_));

        prev_state_ = state.clone(); have_prev_ = true;
        prev_fail_ = exec_fail; prev_succ_ = exec_succ; prev_pick_ = action;

        return action;
    }

    // ---------------------------------------------------------------
    //  update – called after the action is actually executed
    // ---------------------------------------------------------------
    void update(int action, bool imitate) {
        
        if(action < 0 || num_actions_ <= action)
            action = 0;
        
        // Update RNN state for next step (always needed)
        prev_action_ = torch::tensor({action}, torch::kLong);

        if (training_) {
            // exactly one predict() must precede every recorded update(); otherwise there is nothing consistent to learn from
            if (episode_states_.size() != episode_actions_.size() + 1) return;

            freq_[action] += 1;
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

    int episodes_done() const { return episode_count_; }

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
    // ---------------------------------------------------------------
    //  small helpers
    // ---------------------------------------------------------------
    static double to_double(double v) { return v; }
    static double to_double(const torch::Tensor& t) { return t.item<double>(); }

    static std::string now_str() {
        std::time_t t = std::time(nullptr);
        char buf[32] = {};
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::localtime(&t));
        return buf;
    }

    static bool file_has_content(const std::string& p) {
        std::error_code ec;
        return fs::exists(p, ec) && fs::file_size(p, ec) > 0;
    }

    // appends one CSV row; writes the header first when the file is new/empty
    void append_csv(const std::string& name, const std::string& header, const std::string& row) {
        if (model_dir_.empty()) return;
        const std::string path = model_dir_ + "/" + name;
        const bool need_header = !file_has_content(path);
        std::ofstream f(path, std::ios::app);
        if (!f.is_open()) return;
        if (need_header) f << header << '\n';
        f << row << '\n';
        f.flush();
    }

    // restores episode_count_ / train_steps_total_ from the last row of training_log.csv
    void load_progress() {
        std::ifstream f(model_dir_ + "/training_log.csv");
        if (!f.is_open()) return;
        std::string line, header, last;
        if (!std::getline(f, header)) return;
        while (std::getline(f, line)) if (!line.empty()) last = line;
        if (last.empty()) return;
        auto split = [](const std::string& s) {
            std::vector<std::string> v; std::stringstream ss(s); std::string tok;
            while (std::getline(ss, tok, ',')) v.push_back(tok);
            return v;
        };
        auto h = split(header), l = split(last);
        for (size_t i = 0; i < h.size() && i < l.size(); ++i) {
            try {
                if (h[i] == "episode") episode_count_ = std::stoi(l[i]) + 1;
                if (h[i] == "total_steps") train_steps_total_ = std::stoll(l[i]);
            } catch (...) {}
        }
    }

    // model/value/optimizer are written to *.tmp first and then renamed, so a crash cannot leave a half-written checkpoint
    void save_checkpoint() {
        try {
            const std::string names[3] = {"model.pt", "value.pt", "optimizer.pt"};
            torch::save(model_,      model_dir_ + "/model.pt.tmp");
            torch::save(value_,      model_dir_ + "/value.pt.tmp");
            torch::save(*optimizer_, model_dir_ + "/optimizer.pt.tmp");
            for (const auto& nm : names) {
                std::error_code ec;
                fs::rename(model_dir_ + "/" + nm + ".tmp", model_dir_ + "/" + nm, ec);
                if (ec) {
                    fs::copy_file(model_dir_ + "/" + nm + ".tmp", model_dir_ + "/" + nm,
                                  fs::copy_options::overwrite_existing, ec);
                    if (ec) log("[WARN] could not replace " + nm + ": " + ec.message());
                }
            }
        } catch (const std::exception& e) {
            log(std::string("[WARN] checkpoint save failed: ") + e.what());
        }
    }

    void train(bool terminal) {
        const auto t_start = std::chrono::steady_clock::now();
        const int64_t H = PlayerPolicyNetImpl::PRED_HEADS;
        const int64_t n = (int64_t)episode_actions_.size();
        if ((int64_t)episode_states_.size() < n || (int64_t)episode_prev_.size() < n || n < 2) {
            log("[WARN] inconsistent rollout buffers (states=" + std::to_string(episode_states_.size()) +
                ", actions=" + std::to_string(n) + "): rollout dropped");
            reset_rollout();
            return;
        }
        int deaths = 0;
        for (int64_t t = 0; t < n; ++t) deaths += episode_dones_[t] ? 1 : 0;   // before the terminal flag is set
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

        // ---- rollout statistics (before advantage normalisation) ----
        double sum_r = 0, r_min = 1e30, r_max = -1e30, mean_v = 0, mean_ret = 0, adv_m = 0, adv_s = 0;
        for (int64_t t = 0; t < N; ++t) {
            sum_r += episode_rewards_[t];
            r_min = std::min(r_min, episode_rewards_[t]); r_max = std::max(r_max, episode_rewards_[t]);
            mean_v += episode_values_[t]; mean_ret += ret[t]; adv_m += adv[t];
        }
        mean_v /= N; mean_ret /= N; adv_m /= N;
        double var_ret = 0, var_res = 0;
        for (int64_t t = 0; t < N; ++t) {
            adv_s += (adv[t] - adv_m) * (adv[t] - adv_m);
            var_ret += (ret[t] - mean_ret) * (ret[t] - mean_ret);
            double res = ret[t] - episode_values_[t], res_m = mean_ret - mean_v;
            var_res += (res - res_m) * (res - res_m);
        }
        adv_s = std::sqrt(adv_s / std::max<int64_t>(1, N - 1));
        const double explained_var = var_ret > 1e-12 ? 1.0 - var_res / var_ret : 0.0;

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

        double st_loss = 0, st_pl = 0, st_vl = 0, st_ent = 0, st_kl = 0, st_clip = 0, st_gn = 0;
        int epochs_run = 0, nonfinite = 0;

        for (int ep = 0; ep < ppo_epochs_; ++ep) {
            model_->reset_memory();
            optimizer_->zero_grad();

            double e_loss = 0, e_pl = 0, e_vl = 0, e_ent = 0, e_kl = 0, e_clip = 0;
            int64_t n_pol = 0;

            for (int64_t t = 0; t < N; ++t) {
                // same previous action that the network saw while collecting the rollout
                auto prev_action = torch::tensor({episode_prev_[t]}, torch::kLong);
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
            }

            for (auto& p : all_params)
                if (p.grad().defined()) p.grad().mul_(1.0 / N);
            const double gn = to_double(torch::nn::utils::clip_grad_norm_(all_params, max_grad_norm_));

            double dn = (double)std::max<int64_t>(1, n_pol);
            st_loss = e_loss / N; st_vl = e_vl / N;
            st_pl = e_pl / dn; st_ent = e_ent / dn; st_kl = e_kl / dn; st_clip = e_clip / dn; st_gn = gn;

            const bool finite  = std::isfinite(gn) && std::isfinite(e_loss);
            const bool kl_stop = (ep > 0 && st_kl > kl_stop_);   // policy already moved far enough: do NOT take this step
            bool stepped = false;
            if (finite && !kl_stop) {
                optimizer_->step();
                stepped = true;
                ++epochs_run;
            } else if (!finite) {
                optimizer_->zero_grad();
                ++nonfinite;
            }

            {   // ---- one row per PPO epoch ----
                std::ostringstream row;
                row << std::setprecision(8)
                    << now_str() << ',' << episode_count_ << ',' << ep << ',' << (stepped ? 1 : 0) << ','
                    << st_loss << ',' << st_pl << ',' << st_vl << ',' << st_ent << ',' << st_kl << ','
                    << st_clip << ',' << st_gn;
                append_csv("epoch_log.csv",
                           "timestamp,episode,ppo_epoch,stepped,loss,policy_loss,value_loss,entropy,approx_kl,clipfrac,grad_norm",
                           row.str());
            }
            if (!finite || kl_stop) break;
        }

        save_checkpoint();

        const double mean_r = sum_r / N;
        const int64_t forced_cnt = N - cnt;
        train_steps_total_ += n;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        log("Episode " + std::to_string(episode_count_) +
            " | steps=" + std::to_string(n) + (terminal ? " (battle end)" : "") +
            " | epochs=" + std::to_string(epochs_run) +
            " | loss=" + std::to_string(st_loss) +
            " | policy=" + std::to_string(st_pl) +
            " | value=" + std::to_string(st_vl) +
            " | entropy=" + std::to_string(st_ent) +
            " | kl=" + std::to_string(st_kl) +
            " | clipfrac=" + std::to_string(st_clip) +
            " | grad_norm=" + std::to_string(st_gn) +
            " | mean_reward=" + std::to_string(mean_r) +
            " | expl_var=" + std::to_string(explained_var) +
            " | forced=" + std::to_string(forced_cnt) +
            (nonfinite ? " | NON-FINITE epochs=" + std::to_string(nonfinite) : std::string()));

        auto fr = freq_ / (double)n;

        {   // ---- one row per rollout / episode ----
            std::ostringstream row;
            row << std::setprecision(8)
                << now_str() << ',' << episode_count_ << ',' << train_steps_total_ << ',' << n << ','
                << (terminal ? 1 : 0) << ',' << epochs_run << ','
                << st_loss << ',' << st_pl << ',' << st_vl << ',' << st_ent << ',' << st_kl << ',' << st_clip << ','
                << mean_r << ',' << sum_r << ',' << r_min << ',' << r_max << ','
                << deaths << ',' << forced_cnt << ',' << (double)forced_cnt / N << ','
                << mean_v << ',' << mean_ret << ',' << explained_var << ',' << adv_m << ',' << adv_s << ','
                << st_gn << ',' << nonfinite << ','
                << roll_fail_[0] << ',' << roll_fail_[1] << ',' << roll_fail_[2] << ','
                << roll_succ_[0] << ',' << roll_succ_[1] << ',' << roll_succ_[2];
            for (int k = 0; k < num_actions_; ++k) row << ',' << fr[k].item<float>();
            row << ',' << secs;
            append_csv("training_log.csv",
                       "timestamp,episode,total_steps,rollout_steps,terminal,ppo_epochs_run,"
                       "loss,policy_loss,value_loss,entropy,approx_kl,clipfrac,"
                       "mean_reward,sum_reward,reward_min,reward_max,"
                       "deaths,forced_steps,forced_frac,"
                       "mean_value,mean_return,explained_var,adv_mean_raw,adv_std_raw,"
                       "grad_norm,nonfinite_epochs,"
                       "fail_wall,fail_adjacent,fail_flank,succ_wall,succ_adjacent,succ_flank,"
                       "freq_0,freq_1,freq_2,freq_3,freq_4,freq_5,freq_6,duration_sec",
                       row.str());
        }

        log("Episode metadata:\nfrequency:");
        log(fr);

        episode_count_++;
        reset_rollout();
        std::cout << "Episode passed!" << std::endl;
    }

    void reset_rollout() {
        freq_ = torch::zeros({num_actions_});
        have_prev_ = false;
        episode_states_.clear();
        episode_prev_.clear();
        episode_actions_.clear();
        episode_rewards_.clear();
        episode_dones_.clear();
        episode_logp_.clear();
        episode_values_.clear();
        episode_forced_.clear();
        episode_masks_.clear();
        for (int k = 0; k < 3; ++k) roll_fail_[k] = roll_succ_[k] = 0;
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
    int roll_fail_[3] = {}, roll_succ_[3] = {};      // same counters, but per rollout (go to training_log.csv)

    double gamma_ = 0.9, gamma_fap_ = 0.9;
    // PPO hyper-parameters
    double lambda_ = 0.95, clip_eps_ = 0.2, ent_coef_ = 0.01, vf_coef_ = 0.5,
           max_grad_norm_ = 0.5, kl_stop_ = 0.05;
    int ppo_epochs_ = 3, min_train_steps_ = 64;

    std::string model_dir_;

    PlayerPolicyNet model_{nullptr};
    ValueNet value_{nullptr};
    std::unique_ptr<torch::optim::AdamW> optimizer_{nullptr};


    torch::Tensor prev_action_, freq_;
    std::vector<torch::Tensor> episode_states_;   // raw observations [1,C,H,W] each step
    std::vector<int> episode_prev_;               // action that preceded each stored observation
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
    long long train_steps_total_ = 0;
    std::ofstream log_file_;
};

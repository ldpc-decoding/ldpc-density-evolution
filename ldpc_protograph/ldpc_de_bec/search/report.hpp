#pragma once
#include "search.hpp"
#include "../decoder/Decoder.cpp"

namespace search {
inline Top snapshot(const Archive& archive) {
    auto& cfg = archive.cfg;
    Top overall;
    for (int i = 0; i < 4; ++i) {
        const auto& group = archive.leaders[i];
        auto dir = cfg.dir/names[i];
        atomic_write(dir/"leaderboard.csv",ranking(group));
        if (!group.empty()) atomic_write(dir/"best_matrix.txt",matrix_text(group.front().bits));
        for (const auto& result : group) insert(overall,result,cfg.top);
    }
    atomic_write(cfg.dir/"leaderboard.csv",ranking(overall));
    if (!overall.empty()) save_best(cfg,overall.front());
    return overall;
}

// Simulate random permutation lifts on the all-zero codeword.
// A frame failure means any remaining erasure, before random guessing.
inline void monte_carlo(const Config& cfg, const Result& item, std::ostream& out) {
    if (!cfg.frames) return;
    auto h = decode(item.bits);
    std::mt19937 rng(cfg.seed);
    int z = cfg.lift;
    Matrix lifted(rows*z,std::vector<int>(cols*z));
    std::vector<int> perm(z);
    std::iota(perm.begin(),perm.end(),0);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) if (h[i][j]) {
            std::shuffle(perm.begin(),perm.end(),rng);
            for (int k = 0; k < z; ++k) lifted[i*z+k][j*z+perm[k]] = 1;
        }
    Decoder decoder(lifted);
    for (double offset : {-0.04,-0.02,0.0,0.02}) {
        double eps = std::clamp(item.score+offset,0.,1.);
        std::bernoulli_distribution erased(eps);
        int failed = 0;
        uint64_t remaining = 0;
        std::vector<int> word(cols*z);
        for (int n = 0; n < cfg.frames; ++n) {
            for (auto& bit : word) bit = erased(rng) ? -1 : 0;
            auto decoded = decoder.decode(word,cfg.iterations);
            auto count = std::count(decoded.begin(),decoded.end(),-1);
            remaining += count;
            failed += count > 0;
        }
        out << item.bits << ',' << eps << ',' << z << ',' << cfg.frames << ',' << failed << ','
            << double(failed)/cfg.frames << ',' << double(remaining)/cfg.frames/word.size() << '\n';
    }
}

inline void report(const Archive& archive) {
    auto& cfg = archive.cfg;
    auto dir = cfg.dir;
    auto peg = PegGenerator().build();
    Result baseline{Graph(peg).threshold(cfg.iterations,cfg.target),encode(peg),"peg",0};
    Top finalists{baseline};
    std::set<string> champions{baseline.bits};
    for (int method = 0; method < 4; ++method) {
        const auto& group = archive.leaders[method];
        if (!group.empty()) champions.insert(group.front().bits);
        for (size_t i = 0; i < group.size(); ++i) {
            auto path = dir/names[method]/("rank_"+std::to_string(i+1)+".txt");
            atomic_write(path,matrix_text(group[i].bits));
            finalists.push_back(group[i]);
        }
    }
    std::map<string,double> erasure,ber,fer;
    std::ostringstream thresholds,validation,trace,curves,mc;
    thresholds << "method,matrix,iterations,metric,target,threshold\n" << std::setprecision(17);
    validation << "matrix,threshold,extended_threshold,erasure,ber,fer_est,edges,row_degrees,col_degrees\n"
               << std::setprecision(18);
    trace << "matrix,epsilon,iteration,erasure,ber,fer_est";
    for (int j=0; j<cols; ++j) trace << ",p" << j;
    trace << '\n' << std::setprecision(18);
    curves << "matrix,epsilon,iterations,erasure,ber,fer_est\n" << std::setprecision(14);
    mc << "matrix,epsilon,lift,frames,failed,fer,erasure\n" << std::setprecision(14);

    std::set<int> steps{10,20,50,100,cfg.iterations};
    std::set<string> completed;
    for (const auto& item : finalists) {
        string method = item.params.substr(0,item.params.find(','));
        const string& bits = item.bits;
        Graph graph(decode(bits));
        for (int n : steps) {
            auto measure = [&](const string& metric, double target) {
                double threshold = graph.threshold(n,metric=="ber" ? target*2 : target,
                                                   metric=="fer_est" ? cfg.lift : 0);
                thresholds << method << ',' << bits << ',' << n << ',' << metric << ','
                           << target << ',' << threshold << '\n';
                return threshold;
            };
            for (double p : {1e-4,1e-5,1e-6,1e-7,1e-8,1e-10,1e-12}) measure("erasure",p);
            for (double p : {1e-4,1e-6,1e-7,1e-8}) measure("ber",p);
            for (double p : {1e-2,1e-3,1e-4,1e-5,1e-6}) measure("fer_est",p);
        }
        if (!completed.insert(bits).second) continue;
        long double checked = graph.threshold<long double>(cfg.iterations,cfg.target);
        if (std::abs(checked-item.score) > tolerance)
            throw std::runtime_error("Threshold precision mismatch for "+bits);
        std::vector<Symbols<long double>> history;
        auto p = graph.de<long double>(item.score,cfg.iterations,&history);
        validation << bits << ',' << item.score << ',' << checked << ',' << p.mean() << ','
                   << p.mean()/2 << ',' << p.fer(cfg.lift) << ',' << graph.edges;
        auto degrees = [&](const auto& masks) {
            validation << ',';
            for (auto mask : masks) validation << __builtin_popcount(mask) << ' ';
        };
        degrees(graph.checks);
        degrees(graph.bits);
        validation << '\n';
        int t = 0;
        for (const auto& symbols : history) {
            trace << bits << ',' << item.score << ',' << t++ << ',' << symbols.mean() << ','
                  << symbols.mean()/2 << ',' << symbols.fer(cfg.lift);
            for (auto value : symbols.p) trace << ',' << value;
            trace << '\n';
        }
        erasure[bits] = item.score;
        ber[bits] = graph.threshold(cfg.iterations,2*cfg.target);
        fer[bits] = graph.threshold(cfg.iterations,1e-4,cfg.lift);
        if (champions.count(bits)) {
            for (int k = 0; k <= 1000; ++k) {
                double eps = k/1000.;
                std::vector<Symbols<double>> points;
                graph.de(eps,*steps.rbegin(),&points);
                for (int n : steps) {
                    const auto& point = points[n];
                    curves << bits << ',' << eps << ',' << n << ',' << point.mean() << ','
                           << point.mean()/2 << ',' << point.fer(cfg.lift) << '\n';
                }
            }
            monte_carlo(cfg,item,mc);
        }
    }
    auto save_ranking = [&](const string& metric, const auto& scores) {
        Top sorted;
        for (auto item : finalists) {
            if (item.params == "peg") continue;
            item.score = scores.at(item.bits);
            insert(sorted,item,cfg.top);
        }
        atomic_write(dir/("leaderboard_"+metric+".csv"),ranking(sorted));
    };
    save_ranking("erasure",erasure);
    save_ranking("ber",ber);
    save_ranking("fer",fer);
    atomic_write(dir/"peg.txt",matrix_text(baseline.bits));
    atomic_write(dir/"thresholds.csv",thresholds.str());
    atomic_write(dir/"numerical_validation.csv",validation.str());
    atomic_write(dir/"iterations.csv",trace.str());
    atomic_write(dir/"curves.csv",curves.str());
    atomic_write(dir/"monte_carlo.csv",mc.str());
}
} // namespace search

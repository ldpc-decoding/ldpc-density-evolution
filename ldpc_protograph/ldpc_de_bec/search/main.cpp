#include "report.hpp"
#include <atomic>
#include <cstdlib>
#include <csignal>
#include <iostream>
#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace search {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

Config parse(int argc, char** argv) {
    Config cfg;
    std::map<string,int*> options{
        {"--threads",&cfg.threads},{"--iterations",&cfg.iterations},{"--lift",&cfg.lift},
        {"--top",&cfg.top},{"--runs",&cfg.runs},{"--seconds",&cfg.seconds},{"--seed",&cfg.seed},
        {"--max-fractional",&cfg.fractional_limit},{"--min-col",&cfg.min_col},
        {"--min-row",&cfg.min_row},{"--epochs",&cfg.epochs},{"--rounds",&cfg.rounds},
        {"--frames",&cfg.frames}
    };
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (key == "--resume") { cfg.resume = true; continue; }
        if (++i == argc) throw std::invalid_argument("Missing value for "+key);
        string value = argv[i];
        if (key == "--output") { cfg.dir = value; continue; }
        size_t used = 0;
        if (key == "--target") cfg.target = std::stod(value,&used);
        else if (options.count(key)) *options.at(key) = std::stoi(value,&used);
        else throw std::invalid_argument("Unknown option "+key);
        if (used != value.size()) throw std::invalid_argument("Invalid value for "+key);
    }
    if (cfg.dir.empty() || cfg.threads < 1 || cfg.top < 1 || cfg.runs < 0 ||
        cfg.seconds < 1 || cfg.seed < 0 || cfg.iterations < 1 || cfg.lift < 1 ||
        cfg.lift > 2000 || cfg.frames < 0 || cfg.epochs < 1 || cfg.rounds < 1 ||
        cfg.fractional_limit < 0 || cfg.fractional_limit > 12 ||
        cfg.min_col < 1 || cfg.min_col > rows || cfg.min_row < 1 || cfg.min_row > cols ||
        !(cfg.target > 0 && cfg.target < 0.5))
        throw std::invalid_argument("Specify --output DIR and valid search settings");
    auto cpus = std::getenv("SLURM_CPUS_PER_TASK");
    if (cpus && cfg.threads > std::stoi(cpus)) throw std::invalid_argument("Exceeds Slurm allocation");
    return cfg;
}

struct Stats {
    uint64_t count=0, skipped=0, overflow=0, tested=0, valid=0;
};
struct Bin {
    uint64_t runs=0, skipped=0, successful=0;
    double best=0;
};
using Bins = std::map<string,Bin>;
struct State {
    std::array<Stats,4> stats{};
    Bins bins;
    std::array<std::vector<std::pair<double,double>>,4> progress;
    uint64_t history_bytes = 0;
};

void checkpoint(const Archive& archive, const State& state) {
    std::ostringstream s;
    s << std::setprecision(17) << archive.elapsed() << ' ' << state.history_bytes << '\n';
    for (int m=0; m<4; ++m) {
        const auto& st = state.stats[m];
        s << st.count << ' ' << st.skipped << ' ' << st.overflow << ' ' << st.tested << ' '
          << st.valid << ' ' << archive.leaders[m].size() << '\n';
        for (auto& item : archive.leaders[m])
            s << item.score << ' ' << item.bits << ' ' << item.elapsed << ' ' << item.params << '\n';
    }
    s << state.bins.size() << '\n';
    for (const auto& [key,bin] : state.bins)
        s << key << ' ' << bin.runs << ' ' << bin.skipped << ' ' << bin.successful << ' ' << bin.best << '\n';
    for (const auto& series : state.progress) {
        s << series.size() << '\n';
        for (auto [elapsed,score] : series) s << elapsed << ' ' << score << '\n';
    }
    atomic_write(archive.cfg.dir/"checkpoint.state",s.str());
}

void prepare(Archive& archive, State& state) {
    auto& cfg = archive.cfg;
    fs::create_directories(cfg.dir);
#ifdef __linux__
    // Keep the lock for the process lifetime, including final reports.
    int fd = open((cfg.dir/".lock").c_str(),O_RDWR|O_CREAT,0600);
    if (fd < 0 || flock(fd,LOCK_EX|LOCK_NB)) throw std::runtime_error("Output directory is busy");
#endif
    fs::path history = cfg.dir/"history.csv";
    fs::path config = cfg.dir/"config.json";
    if (!cfg.resume) {
        for (const auto& entry : fs::directory_iterator(cfg.dir))
            if (entry.path().filename() != ".lock")
                throw std::runtime_error("Use an empty output directory or --resume");
        for (auto name : names) fs::create_directories(cfg.dir/name);
        atomic_write(config,cfg.json());
        atomic_write(history,string("seconds,")+fields+",tested,valid,best,status,run_seconds\n");
        state.history_bytes = fs::file_size(history);
        checkpoint(archive,state);
        return;
    }
    std::ifstream saved(config);
    string settings;
    if (!std::getline(saved,settings) || settings+"\n" != cfg.json())
        throw std::runtime_error("Resume requires original arguments and config.json");
    std::ifstream input(cfg.dir/"checkpoint.state");
    input.exceptions(std::ios::failbit|std::ios::badbit);
    input >> archive.previous >> state.history_bytes;
    for (int m=0; m<4; ++m) {
        auto& st = state.stats[m];
        size_t n;
        input >> st.count >> st.skipped >> st.overflow >> st.tested >> st.valid >> n;
        if (n > size_t(cfg.top)) throw std::runtime_error("Invalid checkpoint size");
        for (size_t i=0; i<n; ++i) {
            Result item;
            input >> item.score >> item.bits >> item.elapsed >> item.params;
            insert(archive.leaders[m],item,cfg.top);
            archive.record = std::max(archive.record,item.score);
        }
    }
    size_t entries;
    input >> entries;
    for (size_t i=0; i<entries; ++i) {
        string key;
        input >> key;
        auto& bin = state.bins[key];
        input >> bin.runs >> bin.skipped >> bin.successful >> bin.best;
    }
    for (auto& series : state.progress) {
        input >> entries;
        series.resize(entries);
        for (auto& point : series) input >> point.first >> point.second;
    }
    if (fs::exists(cfg.dir/"record.state")) {
        int method;
        Result item;
        std::ifstream record(cfg.dir/"record.state");
        if (!(record >> method >> item.score >> item.bits >> item.elapsed >> item.params))
            throw std::runtime_error("Unreadable record");
        insert(archive.leaders.at(method),item,cfg.top);
        archive.record = std::max(archive.record,item.score);
    }
    if (fs::file_size(history) < state.history_bytes) throw std::runtime_error("Truncated history");
    // Discard only an uncommitted tail. Its run IDs are rescheduled.
    fs::resize_file(history,state.history_bytes);
}

void publish(const Archive& archive, const State& state, string phase) {
    auto overall = snapshot(archive);
    std::ostringstream info, perf;
    double elapsed = archive.elapsed();
    info << std::setprecision(17) << "{\"status\":\"" << phase << "\",\"seconds\":" << elapsed << ",\"best\":";
    if (overall.empty()) info << "null";
    else info << overall.front().score;
    info << ",\"runs\":[";
    perf << "method,runs,skipped,overflow,tested,valid,candidates_per_second\n";
    for (int m=0; m<4; ++m) {
        const auto& s = state.stats[m];
        info << (m ? "," : "") << s.count;
        perf << names[m] << ',' << s.count << ',' << s.skipped << ',' << s.overflow << ','
             << s.tested << ',' << s.valid << ',' << s.tested/std::max(elapsed,1e-6) << '\n';
    }
    info << "]}\n";
    atomic_write(archive.cfg.dir/"performance.csv",perf.str());
    std::ostringstream bins, progress;
    bins << "method,start_epsilon_bin,lr,mode,adam_steps,temperature,runs,skipped,successful,best\n" << std::setprecision(14);
    for (const auto& [key,bin] : state.bins)
        bins << key << ',' << bin.runs << ',' << bin.skipped << ',' << bin.successful << ',' << bin.best << '\n';
    progress << "method,seconds,threshold\n" << std::setprecision(14);
    for (int m=0; m<4; ++m)
        for (auto [time,score] : state.progress[m])
            progress << names[m] << ',' << time << ',' << score << '\n';
    atomic_write(archive.cfg.dir/"parameter_statistics.csv",bins.str());
    atomic_write(archive.cfg.dir/"progress.csv",progress.str());
    atomic_write(archive.cfg.dir/"summary.json",info.str());
    std::cout << info.str() << std::flush;
}

// Fixed method allocation for 4, 8, ..., 112 workers. On smaller allocations
// rotate methods between intervals. Only ranking updates share a lock.
void execute(Archive& archive, State& state) {
    auto& cfg = archive.cfg;
    std::ofstream log;
    log.exceptions(std::ios::badbit|std::ios::failbit);
    log.open(cfg.dir/"history.csv",std::ios::binary|std::ios::app);
    std::array<std::atomic<uint64_t>,4> next;
    for (int m=0; m<4; ++m) next[m] = state.stats[m].count;
    int interval = 0;
    double last = archive.elapsed();
    const double limit = cfg.seconds*0.95;
    while (!interrupted && archive.elapsed() < limit) {
        auto pool = archive.leaders;
        double slice = cfg.threads < 4 ? 0.5 : (cfg.runs || interval == 0 ? 4.0 : 15.0);
        double end = std::min(limit,archive.elapsed() + slice);
        std::vector<std::ostringstream> buffers(cfg.threads);
        std::vector<Stats> counts(cfg.threads);
        std::vector<Bins> bins(cfg.threads);
        std::exception_ptr error;
        std::atomic<bool> failed{false};
        #pragma omp parallel num_threads(cfg.threads)
        {
            int thread = omp_get_thread_num();
            int method = (thread + interval)%4;
            try {
                if (omp_get_num_threads() != cfg.threads)
                    throw std::runtime_error("OpenMP worker count differs from --threads");
                auto& stats = counts[thread];
                while (!interrupted && !failed && archive.elapsed() < end) {
                    uint64_t id = next[method]++;
                    if (cfg.runs && id >= uint64_t(cfg.runs)) break;
                    double start = archive.elapsed();
                    double progress = cfg.runs ? double(id)/cfg.runs : start/cfg.seconds;
                    Trial job = run(archive,method,id,pool[method],progress);
                    ++stats.count;
                    stats.skipped += job.status == "skipped";
                    stats.overflow += job.status == "overflow";
                    stats.tested += job.tested;
                    stats.valid += job.valid;
                    std::ostringstream key;
                    key << names[method] << ',' << std::round(job.start*40)/40 << ',' << job.lr
                        << ',' << job.mode << ',' << job.adam << ',' << job.temperature;
                    auto& bin = bins[thread][key.str()];
                    ++bin.runs;
                    bin.skipped += job.status == "skipped";
                    bin.successful += job.valid > 0;
                    bin.best = std::max(bin.best,job.best);
                    buffers[thread] << std::setprecision(12) << archive.elapsed() << ',' << job.params()
                                    << ',' << job.tested << ',' << job.valid << ',' << job.best
                                    << ',' << job.status << ',' << archive.elapsed()-start << '\n';
                }
            } catch (...) {
                failed = true;
                #pragma omp critical
                { if (!error) error = std::current_exception(); }
            }
        }
        if (error) std::rethrow_exception(error);
        for (int t = 0; t < cfg.threads; ++t) {
            auto& total = state.stats[(t+interval)%4];
            const auto& stats = counts[t];
            total.count += stats.count;
            total.skipped += stats.skipped;
            total.overflow += stats.overflow;
            total.tested += stats.tested;
            total.valid += stats.valid;
            for (const auto& [key,bin] : bins[t]) {
                auto& saved = state.bins[key];
                saved.runs += bin.runs;
                saved.skipped += bin.skipped;
                saved.successful += bin.successful;
                saved.best = std::max(saved.best,bin.best);
            }
            log << buffers[t].str();
        }
        for (int m=0; m<4; ++m) {
            if (archive.leaders[m].empty()) continue;
            auto& series = state.progress[m];
            const auto& winner = archive.leaders[m].front();
            if (series.empty() || winner.score > series.back().second)
                series.emplace_back(winner.elapsed,winner.score);
        }
        ++interval;
        log.flush();
        state.history_bytes = log.tellp();
        if (archive.elapsed()-last >= 30 || interval == 1) {
            checkpoint(archive,state);
            publish(archive,state,"running");
            last = archive.elapsed();
        }
        if (cfg.runs && std::all_of(state.stats.begin(),state.stats.end(),
            [&](const Stats& st){ return st.count >= uint64_t(cfg.runs); })) break;
    }
    checkpoint(archive,state);
}
} // namespace search

int main(int argc,char** argv) {
    using namespace search;
    try {
        auto cfg = parse(argc,argv);
        std::signal(SIGINT,interrupt);
        std::signal(SIGTERM,interrupt);
#ifdef SIGUSR1
        std::signal(SIGUSR1,interrupt);
#endif
        omp_set_dynamic(0);
        self_check();
        Archive archive{cfg};
        State state;
        prepare(archive,state);
        publish(archive,state,"running");
        execute(archive,state);
        if (interrupted) {
            publish(archive,state,"paused");
            return 0;
        }
        publish(archive,state,"validating");
        report(archive);
        publish(archive,state,archive.record < 0 ? "no_candidates" : "finished");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "BEC search: " << e.what() << '\n';
        return 1;
    }
}

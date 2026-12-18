#include "core/thread_pool.h"

#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace dt {

thread_local int ThreadPool::threadDomain_ = -1;

#if defined(__linux__)
const cpu_set_t &processCpus() {
  static const cpu_set_t cpus = []() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) {
      CPU_ZERO(&allowed);
    }
    return allowed;
  }();
  return cpus;
}
#endif

namespace {

#if defined(__linux__)
// The CPUs of each NUMA node that this process may run on (nodes without
// such CPUs left out), from /sys/devices/system/node/node<N>/cpulist.
std::vector<cpu_set_t> numaNodeCpus() {
  std::vector<cpu_set_t> nodes;
  const cpu_set_t &allowed = processCpus();
  if (CPU_COUNT(&allowed) == 0) {
    return nodes;
  }
  for (int node = 0; node < 1024; ++node) {
    std::ifstream file("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    if (!file) {
      if (node > 0 && nodes.empty()) {
        break;
      }
      continue;
    }
    std::string list;
    std::getline(file, list);
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    std::stringstream ranges(list);
    for (std::string range; std::getline(ranges, range, ',');) {
      if (range.empty()) {
        continue;
      }
      const std::size_t dash = range.find('-');
      const int first = std::stoi(range.substr(0, dash));
      const int last = dash == std::string::npos ? first : std::stoi(range.substr(dash + 1));
      for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed)) {
          CPU_SET(cpu, &cpus);
        }
      }
    }
    if (CPU_COUNT(&cpus) > 0) {
      nodes.push_back(cpus);
    }
  }
  return nodes;
}

// The nodes' CPUs merged by socket (physical package of each node's first
// CPU), in order of first appearance: Xeons with sub-NUMA clustering (dell:
// two nodes per socket) give one domain per socket, which keeps the domains
// big enough that a node's columns rarely wait for busy threads.
std::vector<cpu_set_t> socketCpus(const std::vector<cpu_set_t> &nodes) {
  std::vector<cpu_set_t> sockets;
  std::vector<int> packages;
  for (const cpu_set_t &node : nodes) {
    int first = 0;
    while (!CPU_ISSET(first, &node)) {
      ++first;
    }
    int package = -1;
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(first) +
                       "/topology/physical_package_id");
    if (!(file >> package)) {
      return nodes; // unknown: by node
    }
    std::size_t index = 0;
    while (index < packages.size() && packages[index] != package) {
      ++index;
    }
    if (index == packages.size()) {
      packages.push_back(package);
      sockets.push_back(node);
    } else {
      CPU_OR(&sockets[index], &sockets[index], &node);
    }
  }
  return sockets;
}
#endif

// The domains in a repeating order where each appears in proportion to its
// threads (domainOf: thread -> domain), as evenly spread as it can be: each
// step adds its threads to every domain's credit and takes the domain with the
// most (the first on a tie), which then pays all the threads. With as many
// threads on each domain: 0, 1, ..., domains - 1.
std::vector<unsigned> slotOrder(const std::vector<unsigned> &domainOf, unsigned domains) {
  std::vector<std::size_t> threads(domains, 0);
  for (const unsigned domain : domainOf) {
    ++threads[domain];
  }
  std::size_t step = 0;
  for (const std::size_t count : threads) {
    step = std::gcd(step, count);
  }
  std::vector<std::ptrdiff_t> credit(domains, 0);
  std::vector<unsigned> order(domainOf.size() / step);
  for (unsigned &slotDomain : order) {
    unsigned best = 0;
    for (unsigned domain = 0; domain < domains; ++domain) {
      credit[domain] += static_cast<std::ptrdiff_t>(threads[domain] / step);
      if (credit[domain] > credit[best]) {
        best = domain;
      }
    }
    credit[best] -= static_cast<std::ptrdiff_t>(domainOf.size() / step);
    slotDomain = best;
  }
  return order;
}

bool envOff(const char *name) {
  const char *value = std::getenv(name);
  return value && std::string(value) == "0";
}

} // namespace

ThreadPool::ThreadPool(unsigned workerCount, std::function<void()> onStart, bool numa) {
  // Thread t (0: the calling thread, t: worker t - 1) is in domain domainOf[t].
  std::vector<unsigned> domainOf(workerCount + 1, 0u);
#if defined(__linux__)
  std::vector<cpu_set_t> nodes;
  if (numa && !envOff("DT_NUMA")) {
    nodes = numaNodeCpus();
    const char *mode = std::getenv("DT_NUMA");
    if (!(mode && std::string(mode) == "node")) { // DT_NUMA=node: a domain per NUMA node
      nodes = socketCpus(nodes);
    }
  }
  if (nodes.size() >= 2 && workerCount + 1 >= nodes.size()) {
    domainCount_ = static_cast<unsigned>(nodes.size());
    // The threads in proportion to the nodes' CPUs, node 0's first.
    std::size_t cpus = 0;
    for (const cpu_set_t &node : nodes) {
      cpus += static_cast<std::size_t>(CPU_COUNT(&node));
    }
    const std::size_t threads = workerCount + 1;
    std::size_t thread = 0, before = 0;
    for (unsigned domain = 0; domain < domainCount_; ++domain) {
      before += static_cast<std::size_t>(CPU_COUNT(&nodes[domain]));
      const std::size_t end = domain + 1 == domainCount_ ? threads : threads * before / cpus;
      for (; thread < end; ++thread) {
        domainOf[thread] = domain;
      }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &nodes[domainOf[0]]);
    threadDomain_ = static_cast<int>(domainOf[0]);
  }
#else
  (void)numa;
#endif
  local_.resize(domainCount_);
  domainWorkers_.assign(domainCount_, 0u);
  slotOrder_ = slotOrder(domainOf, domainCount_);
  for (unsigned domain = 0; domain < domainCount_; ++domain) {
    workCv_.push_back(std::make_unique<std::condition_variable>());
  }
  workers_.reserve(workerCount);
  for (unsigned index = 0; index < workerCount; ++index) {
    const unsigned domain = domainOf[index + 1];
    ++domainWorkers_[domain];
    std::function<void()> pin;
#if defined(__linux__)
    if (domainCount_ > 1) {
      pin = [cpus = nodes[domain], domain]() {
        pthread_setaffinity_np(pthread_self(), sizeof cpus, &cpus);
        threadDomain_ = static_cast<int>(domain);
      };
    }
#endif
    workers_.emplace_back([this, onStart, pin = std::move(pin), domain]() {
      if (pin) {
        pin();
      }
      if (onStart) {
        onStart();
      }
      workerLoop(domain);
    });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  for (auto &cv : workCv_) {
    cv->notify_all();
  }
  for (std::thread &worker : workers_) {
    worker.join();
  }
}

void ThreadPool::push(std::function<void()> task, bool front, int domain) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::deque<std::function<void()>> &queue = domain >= 0 ? local_[domain] : queue_;
    if (front) {
      queue.push_front(std::move(task));
    } else {
      queue.push_back(std::move(task));
    }
  }
  if (domain >= 0) {
    workCv_[domain]->notify_one();
    return;
  }
  for (auto &cv : workCv_) { // a global task: any domain's worker may take it
    cv->notify_one();
  }
  idleCv_.notify_one(); // a thread in waitIdle() can help
}

void ThreadPool::submit(std::function<void()> task) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++pending_;
  }
  push(
      [this, task = std::move(task), doing = trace::current()]() {
        trace::Doing scope(doing); // the task does what its creator did (--profile)
        try {
          task();
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!firstError_) {
            firstError_ = std::current_exception();
          }
        }
        finishTask();
      },
      /*front=*/false);
}

void ThreadPool::finishTask() {
  bool idle;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    idle = --pending_ == 0;
  }
  if (idle) {
    idleCv_.notify_all();
  }
}

bool ThreadPool::runOne() {
  std::function<void()> task;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) {
      return false;
    }
    task = std::move(queue_.front());
    queue_.pop_front();
  }
  task();
  return true;
}

void ThreadPool::waitIdle() {
  while (true) {
    if (runOne()) {
      continue;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    trace::Doing waiting(trace::Work::Idle);
    idleCv_.wait(lock, [this]() { return pending_ == 0 || !queue_.empty(); });
    if (pending_ == 0) {
      if (firstError_) {
        std::exception_ptr error = firstError_;
        firstError_ = nullptr;
        std::rethrow_exception(error);
      }
      return;
    }
  }
}

void ThreadPool::workerLoop(unsigned domain) {
  std::deque<std::function<void()>> &local = local_[domain];
  std::condition_variable &cv = *workCv_[domain];
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv.wait(lock, [&]() { return stop_ || !local.empty() || !queue_.empty(); });
      std::deque<std::function<void()>> &queue = !local.empty() ? local : queue_;
      if (queue.empty()) {
        return; // stop_ and nothing left to do
      }
      task = std::move(queue.front());
      queue.pop_front();
    }
    task();
  }
}

} // namespace dt

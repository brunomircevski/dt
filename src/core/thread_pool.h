#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/trace.h"

#if defined(__linux__)
#include <sched.h>
#endif

namespace dt {

#if defined(__linux__)
// The CPUs this process may run on, as on the first call (before a
// NUMA-aware ThreadPool pins the calling thread to one node; a forked child
// inherits that thread's mask, and this answer). Empty if unknown.
const cpu_set_t &processCpus();
#endif

// A small work-queue thread pool with two ways to use it:
//
//  * submit(task) + waitIdle(): fire-and-forget tasks (the tree builders spawn
//    one task per large subtree; the task writes its result into the tree).
//  * parallelFor(n, body): fork-join over n independent items. The calling
//    thread works too, and it only ever waits for items that are already
//    running on other threads, so nested parallelFor calls (from inside pool
//    tasks) can never deadlock the pool.
class ThreadPool {
public:
  // `onStart` (optional) runs first on every worker, e.g. to pin it to CPUs.
  // `numa`: if the process may run on CPUs of two or more sockets, the
  // threads (the calling one too, as thread 0) are split over the sockets in
  // proportion to their CPUs and each pinned to its socket's CPUs, and
  // parallelForDomains() runs items on the socket (domain) that owns them.
  // DT_NUMA=0 in the environment turns this off, DT_NUMA=node makes each
  // NUMA node a domain (sub-NUMA clusters too).
  explicit ThreadPool(unsigned workerCount, std::function<void()> onStart = {},
                      bool numa = false);
  ~ThreadPool();

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

  unsigned workerCount() const { return static_cast<unsigned>(workers_.size()); }

  void submit(std::function<void()> task);

  // Run queued tasks on the calling thread until no task is queued or running.
  // Rethrows the first exception thrown by a submitted task.
  void waitIdle();

  template <class Body> void parallelFor(std::size_t count, Body &&body);

  // NUMA domains (nodes) the threads are pinned to; 1 without `numa`.
  unsigned domainCount() const { return domainCount_; }
  // The domain that owns column slot `slot` (its pages are first touched
  // there): the slots go round the domains in proportion to their threads,
  // so with as many threads on each domain, slot % domainCount(). Owning half
  // the columns with 4 of 28 threads left MNIST8M's build no faster than at 24.
  unsigned slotDomain(std::size_t slot) const {
    return domainCount_ < 2 ? 0u : slotOrder_[slot % slotOrder_.size()];
  }

  // parallelFor, where item i is run by a thread of domain domainOf(i) while
  // that domain has items left; then threads take other domains' items. Each
  // domain's items start in index order. One domain: parallelFor.
  template <class DomainOf, class Body>
  void parallelForDomains(std::size_t count, DomainOf &&domainOf, Body &&body);

private:
  void push(std::function<void()> task, bool front, int domain = -1);
  bool runOne();
  void workerLoop(unsigned domain);
  void finishTask();

  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> queue_;
  std::vector<std::deque<std::function<void()>>> local_; // per domain (helpers)
  std::vector<std::unique_ptr<std::condition_variable>> workCv_; // per domain
  std::vector<unsigned> domainWorkers_; // workers (not the calling thread) per domain
  unsigned domainCount_ = 1;
  std::vector<unsigned> slotOrder_; // slotDomain()'s repeating order of domains
  static thread_local int threadDomain_; // the pinned domain of this thread, -1: none
  std::mutex mutex_;
  std::condition_variable idleCv_;
  std::size_t pending_ = 0; // queued + running submit() tasks (guarded by mutex_)
  bool stop_ = false;
  std::exception_ptr firstError_;
};

template <class Body> void ThreadPool::parallelFor(std::size_t count, Body &&body) {
  if (count == 0) {
    return;
  }
  if (count == 1 || workers_.empty()) {
    for (std::size_t index = 0; index < count; ++index) {
      body(index);
    }
    return;
  }

  struct State {
    std::atomic<std::size_t> next{0};
    std::atomic<std::size_t> done{0};
    std::size_t count = 0;
    std::mutex errorMutex;
    std::exception_ptr error;
  };
  auto state = std::make_shared<State>();
  state->count = count;
  auto *bodyPtr = &body; // stays alive until every claimed item is done
  const trace::Work doing = trace::current(); // the helpers do the same (--profile)

  // Claim items until none are left. A helper that starts late finds
  // next >= count and returns without touching `body`.
  auto work = [state, bodyPtr, doing]() {
    trace::Doing scope(doing);
    for (std::size_t index; (index = state->next.fetch_add(1)) < state->count;) {
      try {
        (*bodyPtr)(index);
      } catch (...) {
        std::lock_guard<std::mutex> lock(state->errorMutex);
        if (!state->error) {
          state->error = std::current_exception();
        }
      }
      if (state->done.fetch_add(1) + 1 == state->count) {
        state->done.notify_all();
      }
    }
  };

  const std::size_t helpers = std::min<std::size_t>(count - 1, workers_.size());
  for (std::size_t helper = 0; helper < helpers; ++helper) {
    push(work, /*front=*/true);
  }
  work();
  trace::Doing waiting(trace::Work::Idle);
  for (std::size_t done; (done = state->done.load()) < count;) {
    state->done.wait(done);
  }
  if (state->error) {
    std::rethrow_exception(state->error);
  }
}

template <class DomainOf, class Body>
void ThreadPool::parallelForDomains(std::size_t count, DomainOf &&domainOf, Body &&body) {
  if (domainCount_ < 2 || count < 2 || workers_.empty()) {
    parallelFor(count, body);
    return;
  }
  const unsigned domains = domainCount_;
  struct State {
    std::vector<std::vector<std::size_t>> items; // per domain, ascending
    std::unique_ptr<std::atomic<std::size_t>[]> next;
    std::atomic<std::size_t> done{0};
    std::size_t count = 0;
    std::mutex errorMutex;
    std::exception_ptr error;
  };
  auto state = std::make_shared<State>();
  state->count = count;
  state->items.resize(domains);
  state->next.reset(new std::atomic<std::size_t>[domains]());
  for (std::size_t index = 0; index < count; ++index) {
    state->items[static_cast<unsigned>(domainOf(index)) % domains].push_back(index);
  }
  auto *bodyPtr = &body;
  const trace::Work doing = trace::current();
  auto work = [state, bodyPtr, doing, domains](unsigned home) {
    trace::Doing scope(doing);
    for (unsigned step = 0; step < domains; ++step) {
      const unsigned domain = (home + step) % domains;
      const std::vector<std::size_t> &list = state->items[domain];
      for (std::size_t position; (position = state->next[domain].fetch_add(1)) < list.size();) {
        try {
          (*bodyPtr)(list[position]);
        } catch (...) {
          std::lock_guard<std::mutex> lock(state->errorMutex);
          if (!state->error) {
            state->error = std::current_exception();
          }
        }
        if (state->done.fetch_add(1) + 1 == state->count) {
          state->done.notify_all();
        }
      }
    }
  };
  const unsigned caller = threadDomain_ >= 0 ? static_cast<unsigned>(threadDomain_) : 0u;
  for (unsigned domain = 0; domain < domains; ++domain) {
    std::size_t items = state->items[domain].size();
    if (domain == caller && items > 0) {
      --items; // the calling thread takes one
    }
    const std::size_t helpers = std::min<std::size_t>(items, domainWorkers_[domain]);
    for (std::size_t helper = 0; helper < helpers; ++helper) {
      push([work, domain]() { work(domain); }, /*front=*/true,
           static_cast<int>(domain));
    }
  }
  work(caller); // the caller never waits for items that have not started
  trace::Doing waiting(trace::Work::Idle);
  for (std::size_t done; (done = state->done.load()) < count;) {
    state->done.wait(done);
  }
  if (state->error) {
    std::rethrow_exception(state->error);
  }
}

// pool->parallelFor, or a plain loop when there is no pool (serial backend).
template <class Body> void parallelFor(ThreadPool *pool, std::size_t count, Body &&body) {
  if (pool) {
    pool->parallelFor(count, body);
  } else {
    for (std::size_t index = 0; index < count; ++index) {
      body(index);
    }
  }
}

} // namespace dt

#pragma once

#include "core/clock.hpp"
#include "core/trace.hpp"

namespace sydrix::runtime {

// Adds a CPU event from construction to destruction when there is a trace.
class CpuSpan {
 public:
  CpuSpan(core::Trace* trace, const char* name)
      : trace_(trace), name_(name), start_(trace != nullptr ? core::monotonic_seconds() : 0.0) {}
  CpuSpan(const CpuSpan&) = delete;
  CpuSpan& operator=(const CpuSpan&) = delete;
  ~CpuSpan() {
    if (trace_ != nullptr) {
      trace_->add({core::TraceUnit::kCpu, name_, start_, core::monotonic_seconds()});
    }
  }

 private:
  core::Trace* trace_;
  const char* name_;
  double start_;
};

}  // namespace sydrix::runtime

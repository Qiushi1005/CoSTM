#include "sm_lease_table.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace costm::native {

GlobalSmLeaseTable::GlobalSmLeaseTable(std::size_t max_models,
                                       std::uint32_t budget_sm)
    : records_(max_models) {
  if (max_models == 0 || budget_sm == 0) {
    throw std::invalid_argument("SM lease capacity and budget must be positive");
  }
  audit_.budget_sm = budget_sm;
}

bool GlobalSmLeaseTable::TryAcquireBatch(const SmLeaseRecord* records,
                                         std::size_t count) {
  if (active_count_ != 0) {
    throw std::logic_error("an SM lease batch is already active");
  }
  if (records == nullptr || count == 0 || count > records_.size()) {
    throw std::invalid_argument("SM lease batch is empty or exceeds capacity");
  }

  std::uint64_t total_sm = 0;
  const std::uint64_t squad_id = records[0].squad_id;
  if (squad_id == 0) throw std::invalid_argument("SM lease squad ID is zero");
  for (std::size_t index = 0; index < count; ++index) {
    const SmLeaseRecord& record = records[index];
    if (record.request_id == 0 || record.request_generation == 0 ||
        record.squad_id != squad_id || record.squad_generation == 0 ||
        record.context_slot == 0 || record.actual_sm == 0 ||
        record.actual_sm > audit_.budget_sm) {
      throw std::invalid_argument("SM lease record is invalid");
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      if (records[prior].model_index == record.model_index) {
        throw std::invalid_argument("SM lease batch contains a duplicate model");
      }
    }
    if (total_sm > std::numeric_limits<std::uint32_t>::max() - record.actual_sm) {
      throw std::overflow_error("SM lease sum overflows uint32");
    }
    total_sm += record.actual_sm;
  }
  if (total_sm > audit_.budget_sm) {
    ++audit_.rejected_budget_batches;
    return false;
  }

  std::copy_n(records, count, records_.begin());
  active_count_ = count;
  active_squad_id_ = squad_id;
  audit_.active_sm = static_cast<std::uint32_t>(total_sm);
  audit_.peak_active_sm = std::max(audit_.peak_active_sm, audit_.active_sm);
  ++audit_.acquired_batches;
  audit_.acquired_leases += count;
  return true;
}

void GlobalSmLeaseTable::ReleaseLease(std::uint32_t model_index,
                                      std::uint64_t squad_id,
                                      std::uint64_t squad_generation) {
  if (active_count_ == 0 || squad_id == 0 || squad_id != active_squad_id_ ||
      squad_generation == 0) {
    throw std::logic_error("SM lease release does not match the active batch");
  }
  std::size_t selected = active_count_;
  for (std::size_t index = 0; index < active_count_; ++index) {
    if (records_[index].model_index == model_index &&
        records_[index].squad_generation == squad_generation) {
      selected = index;
      break;
    }
  }
  if (selected == active_count_) {
    throw std::logic_error("SM lease release does not match an active record");
  }
  audit_.active_sm -= records_[selected].actual_sm;
  --active_count_;
  if (selected != active_count_) records_[selected] = records_[active_count_];
  records_[active_count_] = {};
  ++audit_.released_leases;
  if (active_count_ == 0) {
    active_squad_id_ = 0;
    ++audit_.completed_batches;
  }
}

void GlobalSmLeaseTable::RequireQuiescent() const {
  if (active_count_ != 0 || active_squad_id_ != 0 || audit_.active_sm != 0 ||
      audit_.acquired_batches != audit_.completed_batches ||
      audit_.acquired_leases != audit_.released_leases) {
    throw std::logic_error("SM lease table is not quiescent");
  }
}

}  // namespace costm::native

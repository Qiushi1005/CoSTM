#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace costm::native {

struct SmLeaseRecord {
  std::uint32_t model_index = 0;
  std::uint64_t request_id = 0;
  std::uint64_t request_generation = 0;
  std::uint64_t squad_id = 0;
  std::uint64_t squad_generation = 0;
  std::uint32_t context_slot = 0;
  std::uint32_t actual_sm = 0;
};

struct SmLeaseAudit {
  std::uint32_t budget_sm = 0;
  std::uint32_t active_sm = 0;
  std::uint32_t peak_active_sm = 0;
  std::uint64_t acquired_batches = 0;
  std::uint64_t completed_batches = 0;
  std::uint64_t acquired_leases = 0;
  std::uint64_t released_leases = 0;
  std::uint64_t rejected_budget_batches = 0;
};

class GlobalSmLeaseTable {
 public:
  GlobalSmLeaseTable(std::size_t max_models, std::uint32_t budget_sm);

  GlobalSmLeaseTable(const GlobalSmLeaseTable&) = delete;
  GlobalSmLeaseTable& operator=(const GlobalSmLeaseTable&) = delete;

  bool TryAcquireBatch(const SmLeaseRecord* records, std::size_t count);
  void ReleaseLease(std::uint32_t model_index, std::uint64_t squad_id,
                    std::uint64_t squad_generation);
  void RequireQuiescent() const;

  const SmLeaseRecord* active_records() const { return records_.data(); }
  std::size_t active_count() const { return active_count_; }
  const SmLeaseAudit& audit() const { return audit_; }

 private:
  std::vector<SmLeaseRecord> records_;
  std::size_t active_count_ = 0;
  std::uint64_t active_squad_id_ = 0;
  SmLeaseAudit audit_{};
};

}  // namespace costm::native

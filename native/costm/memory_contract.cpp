#include "memory_contract.h"

#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "plan_format.h"

namespace costm::native {
namespace {

std::uint64_t Add(std::uint64_t left, std::uint64_t right) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw std::overflow_error("memory contract byte count overflow");
  }
  return left + right;
}

bool Empty(const ResourceCreationCounters& counters) {
  return counters.contexts == 0 && counters.streams == 0 &&
         counters.events == 0 && counters.modules == 0 &&
         counters.function_registrations == 0 && counters.vmm_arenas == 0;
}

std::string JsonString(const std::string& value) {
  std::ostringstream output;
  output << '"';
  for (const unsigned char character : value) {
    switch (character) {
      case '"': output << "\\\""; break;
      case '\\': output << "\\\\"; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (character < 0x20U) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<unsigned int>(character) << std::dec;
        } else {
          output << static_cast<char>(character);
        }
    }
  }
  output << '"';
  return output.str();
}

void Error(const std::string& model, const std::string& message,
           MemoryContractReport* report) {
  report->errors.push_back(model.empty() ? message : model + ": " + message);
}

}  // namespace

MemoryContractReport BuildMemoryContract(
    const std::vector<const ExecutorAudit*>& audits) {
  MemoryContractReport report;
  report.executor_count = audits.size();
  std::set<const ExecutorAudit*> executor_instances;
  std::set<std::string> model_ids;
  std::set<std::string> artifact_ids;
  std::set<std::uint64_t> allocation_ids;
  std::set<std::uint64_t> context_handles;

  for (const ExecutorAudit* audit : audits) {
    if (audit == nullptr || !executor_instances.insert(audit).second) {
      Error("", "executor audit is null or duplicated", &report);
      continue;
    }
    ModelMemoryContract model;
    model.model_id = audit->model_id;
    model.manifest_sha256 = audit->manifest_sha256;
    model.plan_sha256 = audit->plan_sha256;
    if (model.model_id.empty() || !model_ids.insert(model.model_id).second) {
      Error(model.model_id, "model identity is empty or duplicated", &report);
    }
    if (model.manifest_sha256.size() != 64 ||
        !artifact_ids.insert(model.manifest_sha256).second) {
      Error(model.model_id, "artifact identity is invalid or duplicated", &report);
    }
    if (model.plan_sha256.size() != 64) {
      Error(model.model_id, "plan identity is invalid", &report);
    }
    if (audit->contexts.empty() || audit->arenas.empty()) {
      Error(model.model_id, "context or arena evidence is empty", &report);
    }

    model.context_count = audit->contexts.size();
    if (!audit->contexts.empty()) {
      model.artifact_module_count = audit->contexts.front().module_count;
    }
    for (const ContextAuditRecord& context : audit->contexts) {
      model.module_instance_count =
          Add(model.module_instance_count, context.module_count);
      model.context_handles.push_back(context.context_handle);
      if (context.context_handle == 0 ||
          !context_handles.insert(context.context_handle).second) {
        Error(model.model_id, "context handle is zero or reused", &report);
      }
      if (context.module_count != model.artifact_module_count) {
        Error(model.model_id, "context module counts differ", &report);
      }
    }
    if (model.artifact_module_count == 0 ||
        model.context_count > std::numeric_limits<std::uint64_t>::max() /
                                  model.artifact_module_count ||
        model.module_instance_count !=
            model.context_count * model.artifact_module_count) {
      Error(model.model_id, "module instances do not equal context x artifact modules",
            &report);
    }

    std::uint64_t constant_arenas = 0;
    for (const ArenaAuditRecord& arena : audit->arenas) {
      model.total_declared_bytes =
          Add(model.total_declared_bytes, arena.declared_bytes);
      model.total_mapped_bytes = Add(model.total_mapped_bytes, arena.mapped_bytes);
      model.physical_allocation_identities.push_back(
          arena.physical_allocation_identity);
      if (arena.physical_allocation_identity == 0 ||
          !allocation_ids.insert(arena.physical_allocation_identity).second) {
        Error(model.model_id, "physical allocation handle is zero or reused",
              &report);
      }
      if (arena.declared_bytes == 0 || arena.mapped_bytes < arena.declared_bytes ||
          arena.granularity == 0 ||
          arena.mapped_bytes % arena.granularity != 0) {
        Error(model.model_id, "arena byte or granularity evidence is invalid",
              &report);
      }
      if (arena.kind == static_cast<std::uint32_t>(ArenaKind::kConstant)) {
        ++constant_arenas;
        model.constant_declared_bytes = arena.declared_bytes;
        model.constant_mapped_bytes = arena.mapped_bytes;
      }
    }
    if (constant_arenas != 1) {
      Error(model.model_id, "exactly one constant arena is required", &report);
    }
    if (audit->deployment_creations.vmm_arenas != audit->arenas.size()) {
      Error(model.model_id, "VMM creation count differs from physical arenas",
            &report);
    }
    if (!Empty(audit->measurement_creations) ||
        audit->run.measurement_creation_violations != 0) {
      Error(model.model_id, "measurement created CUDA or VMM resources", &report);
    }

    report.physical_allocation_count =
        Add(report.physical_allocation_count, audit->arenas.size());
    report.total_constant_declared_bytes = Add(
        report.total_constant_declared_bytes, model.constant_declared_bytes);
    report.total_constant_mapped_bytes =
        Add(report.total_constant_mapped_bytes, model.constant_mapped_bytes);
    report.total_arena_declared_bytes =
        Add(report.total_arena_declared_bytes, model.total_declared_bytes);
    report.total_arena_mapped_bytes =
        Add(report.total_arena_mapped_bytes, model.total_mapped_bytes);
    report.models.push_back(std::move(model));
  }
  report.unique_model_count = model_ids.size();
  report.unique_artifact_count = artifact_ids.size();
  if (report.executor_count == 0 ||
      executor_instances.size() != report.executor_count ||
      report.unique_model_count != report.executor_count ||
      report.unique_artifact_count != report.executor_count ||
      allocation_ids.size() != report.physical_allocation_count) {
    Error("", "global executor, artifact, or allocation identity is inconsistent",
          &report);
  }
  report.passed = report.errors.empty();
  return report;
}

std::string MemoryContractJson(const MemoryContractReport& report) {
  std::ostringstream output;
  output << "{\"errors\":[";
  for (std::size_t index = 0; index < report.errors.size(); ++index) {
    if (index != 0) output << ',';
    output << JsonString(report.errors[index]);
  }
  output << "],\"executor_count\":" << report.executor_count
         << ",\"models\":[";
  for (std::size_t index = 0; index < report.models.size(); ++index) {
    if (index != 0) output << ',';
    const ModelMemoryContract& model = report.models[index];
    output << "{\"artifact_module_count\":" << model.artifact_module_count
           << ",\"constant_declared_bytes\":"
           << model.constant_declared_bytes << ",\"constant_mapped_bytes\":"
           << model.constant_mapped_bytes << ",\"context_count\":"
           << model.context_count << ",\"context_handles\":[";
    for (std::size_t item = 0; item < model.context_handles.size(); ++item) {
      if (item != 0) output << ',';
      output << model.context_handles[item];
    }
    output << "],\"manifest_sha256\":" << JsonString(model.manifest_sha256)
           << ",\"model_id\":" << JsonString(model.model_id)
           << ",\"module_instance_count\":" << model.module_instance_count
           << ",\"physical_allocation_identities\":[";
    for (std::size_t item = 0;
         item < model.physical_allocation_identities.size(); ++item) {
      if (item != 0) output << ',';
      output << model.physical_allocation_identities[item];
    }
    output << "],\"plan_sha256\":" << JsonString(model.plan_sha256)
           << ",\"total_declared_bytes\":" << model.total_declared_bytes
           << ",\"total_mapped_bytes\":" << model.total_mapped_bytes << '}';
  }
  output << "],\"passed\":" << (report.passed ? "true" : "false")
         << ",\"physical_allocation_count\":"
         << report.physical_allocation_count
         << ",\"physical_allocation_identity_scope\":"
         << "\"process_local_live_deployment\",\"schema_version\":1"
         << ",\"total_arena_declared_bytes\":"
         << report.total_arena_declared_bytes
         << ",\"total_arena_mapped_bytes\":"
         << report.total_arena_mapped_bytes
         << ",\"total_constant_declared_bytes\":"
         << report.total_constant_declared_bytes
         << ",\"total_constant_mapped_bytes\":"
         << report.total_constant_mapped_bytes
         << ",\"unique_artifact_count\":" << report.unique_artifact_count
         << ",\"unique_model_count\":" << report.unique_model_count << '}';
  return output.str();
}

}  // namespace costm::native

/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 *
 * This file is part of the ParaS Compiler, a component of the ParaS Ecosystem.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utilities/gpu_detection.hpp"
#include "utilities/internal_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace paras_extension {

static inline std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return (char)std::tolower(c); });
  return s;
}

static inline std::string strip_label_prefix(std::string s) {

  auto pos = s.find(':');
  if (pos != std::string::npos)
    s = s.substr(pos + 1);
  trim_inplace(s);
  return s;
}

static unsigned int get_compute_units_nvidia(const std::string &raw_name) {
  std::string n = raw_name;
  std::transform(n.begin(), n.end(), n.begin(), ::toupper);

  if (n.find("GH200") != std::string::npos)
    return 132;
  if (n.find("H200") != std::string::npos)
    return 132;
  if (n.find("H100") != std::string::npos)
    return 132;
  if (n.find("H800") != std::string::npos)
    return 132;

  if (n.find("A100") != std::string::npos)
    return 108;
  if (n.find("A40") != std::string::npos)
    return 84;
  if (n.find("A10G") != std::string::npos)
    return 72;
  if (n.find("A10") != std::string::npos)
    return 72;

  if (n.find("V100") != std::string::npos)
    return 80;

  if (n.find("T4") != std::string::npos)
    return 40;

  if (n.find("RTX 4090") != std::string::npos)
    return 128;
  if (n.find("RTX 4080") != std::string::npos)
    return 76;

  return 0;
}

static inline bool nvidia_supports_fp16(const std::string &computeCapability) {
  if (computeCapability.empty() || computeCapability == "unknown")
    return false;

  const auto dotPos = computeCapability.find('.');

  if (dotPos == std::string::npos)
    return false;

  const int major = std::atoi(computeCapability.substr(0, dotPos).c_str());
  const int minor = std::atoi(computeCapability.substr(dotPos + 1).c_str());

  return major > 5 || (major == 5 && minor >= 3);
}

static inline std::string detect_cuda_version_from_nvidia_smi() {
  std::vector<std::string> lines;
  if (!run_cmd_lines_cached("nvidia-smi 2>/dev/null | head -n 5", lines))
    return {};
  for (auto &ln : lines) {
    auto pos = ln.find("CUDA Version:");
    if (pos == std::string::npos)
      continue;
    std::string s = ln.substr(pos + std::string("CUDA Version:").size());
    trim_inplace(s);
    auto sp = s.find(' ');
    if (sp != std::string::npos)
      s = s.substr(0, sp);
    trim_inplace(s);
    return s;
  }
  return {};
}

static inline std::vector<std::string> split_csv_4(const std::string &ln) {
  std::vector<std::string> tok;
  size_t start = 0;
  while (true) {
    size_t end = ln.find(',', start);
    if (end == std::string::npos) {
      tok.push_back(ln.substr(start));
      break;
    }
    tok.push_back(ln.substr(start, end - start));
    start = end + 1;
  }
  if (tok.size() > 4) {
    std::string name = tok[0];
    for (size_t i = 1; i + 3 < tok.size(); ++i)
      name += "," + tok[i];
    std::vector<std::string> out;
    out.reserve(4);
    out.push_back(std::move(name));
    out.push_back(tok[tok.size() - 3]);
    out.push_back(tok[tok.size() - 2]);
    out.push_back(tok[tok.size() - 1]);
    return out;
  }
  while (tok.size() < 4)
    tok.push_back("");
  return tok;
}

static inline std::vector<std::size_t>
get_visible_nvidia_indices(const std::size_t physicalDeviceCount) {
  std::vector<std::size_t> indices;

  const char *env = std::getenv("CUDA_VISIBLE_DEVICES");

  if (env == nullptr) {
    for (std::size_t i = 0; i < physicalDeviceCount; ++i) {
      indices.push_back(i);
    }
    return indices;
  }

  std::string visibleDevices(env);
  trim_inplace(visibleDevices);

  if (visibleDevices.empty() || visibleDevices == "-1") {
    return indices;
  }

  std::size_t start = 0;
  while (start <= visibleDevices.size()) {
    const std::size_t end = visibleDevices.find(',', start);
    std::string token = visibleDevices.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    trim_inplace(token);

    char *parseEnd = nullptr;
    const long physicalId = std::strtol(token.c_str(), &parseEnd, 10);

    if (parseEnd != token.c_str() && *parseEnd == '\0' && physicalId >= 0 &&
        static_cast<std::size_t>(physicalId) < physicalDeviceCount) {
      const std::size_t index = static_cast<std::size_t>(physicalId);
      if (std::find(indices.begin(), indices.end(), index) == indices.end()) {
        indices.push_back(index);
      }
    }

    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }

  return indices;
}

static inline bool nvidia_supports_fp64(const std::string &compute_cap) {

  const auto dot = compute_cap.find('.');
  if (dot == std::string::npos)
    return false;

  const int major = std::atoi(compute_cap.substr(0, dot).c_str());
  const int minor = std::atoi(compute_cap.substr(dot + 1).c_str());

  if (major > 1)
    return true;

  return major == 1 && minor >= 3;
}

std::vector<sycl::device> detect_nvidia_gpus() {
  std::vector<sycl::device> out;

#ifdef __linux__
  std::vector<std::string> lines;
  if (!run_cmd_lines_cached(
          "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap "
          "--format=csv,noheader,nounits 2>/dev/null",
          lines) ||
      lines.empty()) {
    return out;
  }

  static const std::string cuda_ver = detect_cuda_version_from_nvidia_smi();
  const auto visibleIndices = get_visible_nvidia_indices(lines.size());

  for (std::size_t logicalId = 0; logicalId < visibleIndices.size();
       ++logicalId) {
    const std::size_t physicalId = visibleIndices[logicalId];
    const auto &ln = lines[physicalId];
    auto tokens = split_csv_4(ln);

    std::string name = tokens[0].empty() ? "NVIDIA GPU" : tokens[0];
    std::string mem = tokens[1].empty() ? "0" : tokens[1];
    std::string drv = tokens[2].empty() ? "Unknown" : tokens[2];
    std::string cap = tokens[3].empty() ? "unknown" : tokens[3];

    trim_inplace(name);
    trim_inplace(mem);
    trim_inplace(drv);
    trim_inplace(cap);

    const bool haveFp16 = nvidia_supports_fp16(cap);
    const unsigned long mem_mib = parse_ul_or0(mem);
    const std::uint64_t mem_bytes =
        static_cast<std::uint64_t>(mem_mib) * 1024ULL * 1024ULL;
    const unsigned int computeUnits = get_compute_units_nvidia(name);

    std::string versionString = "Compute Capability " + cap;
    if (!cuda_ver.empty()) {
      versionString += " | CUDA Version " + cuda_ver;
    }

    const bool haveFp64 = nvidia_supports_fp64(cap);

    out.emplace_back(::paras_extension::device_ctor_tag{}, name, "NVIDIA", drv,
                     versionString, computeUnits, 1024, mem_bytes,
                     sycl::info::local_mem_type::local, false, true, false,
                     static_cast<int>(logicalId), haveFp16, haveFp64, true);
  }
#endif

  return out;
}

static inline std::string rocm_smi_cmd(const char *args) {
  return std::string("\"$(command -v rocm-smi || "
                     "echo \"${ROCM_PATH:-/opt/rocm}/bin/rocm-smi\")\" ") +
         args + " 2>/dev/null";
}

static inline std::vector<std::size_t>
visible_indices_from_env(const char *var, std::size_t count) {
  std::vector<std::size_t> all;
  for (std::size_t i = 0; i < count; ++i)
    all.push_back(i);

  const char *env = std::getenv(var);
  if (env == nullptr)
    return all;
  std::string list(env);
  trim_inplace(list);
  if (list.empty() || list == "-1")
    return {};

  std::vector<std::size_t> out;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = list.find(',', start);
    std::string tok = list.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    trim_inplace(tok);
    char *parse_end = nullptr;
    const long v = std::strtol(tok.c_str(), &parse_end, 10);
    if (tok.empty() || *parse_end != '\0' || v < 0 ||
        static_cast<std::size_t>(v) >= count)
      return all;
    if (std::find(out.begin(), out.end(), static_cast<std::size_t>(v)) ==
        out.end())
      out.push_back(static_cast<std::size_t>(v));
    if (end == std::string::npos)
      break;
    start = end + 1;
  }
  return out;
}

struct amd_gpu_info {
  int idx = -1;
  std::string name;
  std::string gfx;
  std::uint64_t vram_total_bytes = 0;
};

static inline std::vector<amd_gpu_info> parse_rocm_smi_product_and_vram() {
  std::vector<amd_gpu_info> gpus;

  auto get = [&](int idx) -> amd_gpu_info & {
    for (auto &g : gpus)
      if (g.idx == idx)
        return g;
    gpus.push_back({});
    gpus.back().idx = idx;
    return gpus.back();
  };

  {
    std::vector<std::string> lines;
    run_cmd_lines_cached(rocm_smi_cmd("--showproductname").c_str(), lines);

    for (auto &ln : lines) {
      auto p = ln.find("GPU[");
      if (p == std::string::npos)
        continue;
      auto q = ln.find("]", p);
      if (q == std::string::npos)
        continue;

      int idx = std::atoi(ln.substr(p + 4, q - (p + 4)).c_str());
      auto &g = get(idx);

      if (ln.find("Card Series:") != std::string::npos) {
        auto k = ln.find("Card Series:");
        std::string s = ln.substr(k + std::string("Card Series:").size());
        trim_inplace(s);
        g.name = s;
      } else if (ln.find("GFX Version:") != std::string::npos) {
        auto k = ln.find("GFX Version:");
        std::string s = ln.substr(k + std::string("GFX Version:").size());
        trim_inplace(s);
        g.gfx = s;
      }
    }
  }

  {
    std::vector<std::string> lines;
    run_cmd_lines_cached(rocm_smi_cmd("--showmeminfo vram").c_str(), lines);

    for (auto &ln : lines) {
      auto p = ln.find("GPU[");
      if (p == std::string::npos)
        continue;
      auto q = ln.find("]", p);
      if (q == std::string::npos)
        continue;

      int idx = std::atoi(ln.substr(p + 4, q - (p + 4)).c_str());

      auto key = std::string("VRAM Total Memory (B):");
      auto k = ln.find(key);
      if (k == std::string::npos)
        continue;

      std::string s = ln.substr(k + key.size());
      trim_inplace(s);

      std::uint64_t bytes = (std::uint64_t)parse_ul_or0(s);
      auto &g = get(idx);
      g.vram_total_bytes = bytes;
    }
  }

  std::sort(gpus.begin(), gpus.end(),
            [](const amd_gpu_info &a, const amd_gpu_info &b) {
              return a.idx < b.idx;
            });
  return gpus;
}

// ROCm 10 has no rocm-smi, so read the GPU list from amd-smi instead.
static inline std::vector<amd_gpu_info> parse_amd_smi() {
  std::vector<amd_gpu_info> gpus;
  std::vector<std::string> lines;
  run_cmd_lines_cached("\"$(command -v amd-smi || echo "
                       "\"${ROCM_PATH:-/opt/rocm}/bin/amd-smi\")\" "
                       "static --asic --vram --json 2>/dev/null",
                       lines);

  auto value = [](const std::string &ln) {
    std::string s = ln.substr(ln.find(':') + 1);
    if (!s.empty() && s.back() == ',')
      s.pop_back();
    trim_inplace(s);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
      s = s.substr(1, s.size() - 2);
    return s;
  };

  bool in_size = false;
  for (auto &ln : lines) {
    if (ln.rfind("\"gpu\":", 0) == 0) {
      gpus.push_back({});
      gpus.back().idx = std::atoi(value(ln).c_str());
      in_size = false;
    } else if (gpus.empty()) {
      continue;
    } else if (ln.rfind("\"market_name\":", 0) == 0) {
      gpus.back().name = value(ln);
    } else if (ln.rfind("\"target_graphics_version\":", 0) == 0) {
      gpus.back().gfx = value(ln);
    } else if (ln.rfind("\"size\":", 0) == 0) {
      in_size = true;
    } else if (in_size && ln.rfind("\"value\":", 0) == 0) {
      // amd-smi labels this "MB", but the number is in MiB.
      gpus.back().vram_total_bytes =
          static_cast<std::uint64_t>(parse_ul_or0(value(ln))) * 1024ULL *
          1024ULL;
      in_size = false;
    }
  }
  return gpus;
}

static inline std::string rocm_driver_version_clean() {
  std::vector<std::string> lines;
  if (!run_cmd_lines_cached(rocm_smi_cmd("--showdriverversion").c_str(), lines))
    return {};
  for (auto &ln : lines) {
    auto p = ln.find("Driver version:");
    if (p == std::string::npos)
      continue;
    std::string s = ln.substr(p + std::string("Driver version:").size());
    trim_inplace(s);
    return s;
  }

  // rocm-smi gave nothing, so ask amd-smi.
  run_cmd_lines_cached("\"$(command -v amd-smi || echo "
                       "\"${ROCM_PATH:-/opt/rocm}/bin/amd-smi\")\" "
                       "static --driver --json 2>/dev/null",
                       lines);
  for (auto &ln : lines) {
    const std::string key = "\"version\":";
    if (ln.rfind(key, 0) != 0)
      continue;
    const auto first = ln.find('"', key.size());
    const auto last = ln.rfind('"');
    if (first != std::string::npos && last > first)
      return ln.substr(first + 1, last - first - 1);
  }
  return {};
}

static inline std::string rocm_release_version() {

  auto v = run_cmd_first_line_cached(
      "cat \"${ROCM_PATH:-/opt/rocm}/.info/version\" 2>/dev/null");
  trim_inplace(v);
  return v;
}

static inline std::uint32_t amd_cu_fallback(const std::string &name,
                                            const std::string &gfx) {
  std::string n = name;
  std::transform(n.begin(), n.end(), n.begin(), ::toupper);

  if (n.find("MI300X") != std::string::npos)
    return 304;
  if (n.find("MI300A") != std::string::npos)
    return 228;

  if (gfx == "gfx942")
    return 304;
  return 0;
}

static inline bool amd_supports_fp64(const amd_gpu_info &gpu) {
  (void)gpu;
  return true;
}

static inline bool amd_supports_fp16(const std::string &gfx) {
  if (gfx.empty())
    return false;

  if (gfx == "gfx908" || gfx == "gfx90a" || gfx == "gfx942" ||
      gfx == "gfx950") {
    return true;
  }

  return false;
}

std::vector<sycl::device> detect_amd_gpus() {
  std::vector<sycl::device> out;

#ifdef __linux__
  // Use rocm-smi if it works; otherwise (ROCm 10+) use amd-smi.
  std::vector<amd_gpu_info> gpus = parse_rocm_smi_product_and_vram();
  if (!gpus.empty()) {
    // rocm-smi is working.
  } else {
    gpus = parse_amd_smi();
  }
  // Neither tool found a GPU.
  if (gpus.empty())
    return out;

  const std::string drv = rocm_driver_version_clean();
  const std::string rel = rocm_release_version();

  std::vector<amd_gpu_info> visible;
  {
    std::vector<amd_gpu_info> rocr;
    for (std::size_t i :
         visible_indices_from_env("ROCR_VISIBLE_DEVICES", gpus.size()))
      rocr.push_back(gpus[i]);
    for (std::size_t i :
         visible_indices_from_env("HIP_VISIBLE_DEVICES", rocr.size()))
      visible.push_back(rocr[i]);
  }

  for (std::size_t logical_id = 0; logical_id < visible.size(); ++logical_id) {
    const auto &g = visible[logical_id];
    std::string name = g.name;
    if (name.empty() || name == "N/A")
      name = g.gfx.empty() ? "AMD GPU" : "AMD GPU (" + g.gfx + ")";

    std::string version = "ROCm";
    if (!rel.empty())
      version += " " + rel;
    if (!g.gfx.empty())
      version += " | " + g.gfx;

    std::uint32_t cus = 0;
    if (cus == 0)
      cus = amd_cu_fallback(name, g.gfx);

    std::uint64_t mem_bytes = g.vram_total_bytes;

    const bool haveFp64 = amd_supports_fp64(g);

    const bool haveFp16 = amd_supports_fp16(g.gfx);

    out.emplace_back(::paras_extension::device_ctor_tag{}, name, "AMD",
                     drv.empty() ? "unknown" : drv, version, cus, 1024,
                     mem_bytes, sycl::info::local_mem_type::local, false, true,
                     false, static_cast<int>(logical_id), haveFp16, haveFp64,
                     false);
  }
#endif

  return out;
}

std::vector<sycl::device> detect_all_gpus() {
  std::vector<sycl::device> out;
  auto n = detect_nvidia_gpus();
  out.insert(out.end(), n.begin(), n.end());

  auto a = detect_amd_gpus();
  out.insert(out.end(), a.begin(), a.end());

  return out;
}

} // namespace paras_extension

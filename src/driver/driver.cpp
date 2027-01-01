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

#include "paras/ParaSVerbose.hpp"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/Attr.h"
#include "clang/AST/AttrIterator.h"
#include "clang/AST/Attrs.inc"
#include "clang/Basic/SourceLocation.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include <algorithm>
#include <chrono>
#include <clang/AST/AST.h>
#include <clang/ASTMatchers/ASTMatchers.h>
#include <clang/Frontend/ASTConsumers.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Rewrite/Core/Rewriter.h>
#include "llvm/Support/MemoryBuffer.h"
#include <clang/Tooling/CommonOptionsParser.h>
#include <clang/Tooling/Tooling.h>
#include <cstdlib>
#include <fstream>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/Program.h>
#include <llvm/Support/Signals.h>
#include <memory>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>

#include <cstdlib>
#include <map>

#include "paras/Executor.hpp"
#include "paras/ParaSConsumer.hpp"
#include "paras/Preprocessor.hpp"

#include "pathfinder.hpp"

bool is_link_only = false;
std::string GlobalOutFile = "";
std::vector<std::string> markForDeletion;

static std::string absoluteNormalized(const std::string &p) {
  llvm::SmallString<256> s(p);
  if (llvm::sys::fs::make_absolute(s))
    return "";
  llvm::sys::path::remove_dots(s, true);
  return std::string(s.str());
}
std::map<std::string, std::string> ppToOriginalSource;
static std::string parasTempDir;

static void cleanupTempFiles() {
  if (std::getenv("PARAS_KEEP_TEMPS"))
    return;
  for (const auto &f : markForDeletion)
    llvm::sys::fs::remove(f);
  markForDeletion.clear();
  if (!parasTempDir.empty())
    llvm::sys::fs::remove(parasTempDir);
}

static std::string transformedFileNameFor(const std::string &ppFile) {
  if (parasTempDir.empty()) {
    llvm::SmallString<128> dir;
    if (!llvm::sys::fs::createUniqueDirectory("paras", dir))
      parasTempDir = std::string(dir.str());
  }
  auto it = ppToOriginalSource.find(ppFile);
  if (!parasTempDir.empty() && it != ppToOriginalSource.end()) {
    llvm::SmallString<256> path(parasTempDir);
    llvm::sys::path::append(path, llvm::sys::path::filename(it->second));
    if (!llvm::sys::fs::exists(path))
      return std::string(path.str());
  }
  return "";
}
std::vector<std::string> transformedSourceFiles;
std::vector<std::string> finalCompilerArgs;

struct ParaSRewrittenHeader {
  std::string originalPath;
  std::string rewrittenPath;
};

std::vector<ParaSRewrittenHeader> rewrittenHeaders;

static std::string yamlQuote(const std::string &value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('\'');
  for (char c : value) {
    if (c == '\'')
      result += "''";
    else
      result.push_back(c);
  }
  result.push_back('\'');
  return result;
}

static std::string createVFSOverlay() {
  if (rewrittenHeaders.empty())
    return {};

  llvm::SmallString<128> overlayPath;
  std::error_code EC =
      llvm::sys::fs::createTemporaryFile("paras_vfs", "yaml", overlayPath);
  if (EC) {
    llvm::errs() << "parascc: cannot create VFS overlay: " << EC.message()
                 << "\n";
    return {};
  }

  llvm::raw_fd_ostream out(overlayPath, EC);
  if (EC) {
    llvm::errs() << "parascc: cannot write VFS overlay: " << EC.message()
                 << "\n";
    return {};
  }

  out << "{\n";
  out << "  'version': 0,\n";
  out << "  'case-sensitive': 'true',\n";
  out << "  'roots': [\n";

  for (size_t i = 0; i < rewrittenHeaders.size(); ++i) {
    const auto &H = rewrittenHeaders[i];
    out << "    { 'type': 'file', 'name': " << yamlQuote(H.originalPath)
        << ", 'external-contents': " << yamlQuote(H.rewrittenPath) << " }";
    if (i + 1 != rewrittenHeaders.size())
      out << ",";
    out << "\n";
  }

  out << "  ]\n";
  out << "}\n";
  out.close();

  std::string result(overlayPath.str());
  markForDeletion.push_back(result);
  return result;
}

static bool isCppSourceFile(const std::string &arg) {
  auto endsWith = [](const std::string &str, const std::string &suffix) {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  return endsWith(arg, ".cpp") || endsWith(arg, ".cc") || endsWith(arg, ".cxx");
}

static void fixDependencyFile(
    const std::vector<std::string> &command,
    const std::vector<std::pair<std::string, std::string>> &sources) {
  std::string depFile;
  for (size_t i = 0; i < command.size(); ++i) {
    if (command[i] == "-MF" && i + 1 < command.size())
      depFile = command[i + 1];
    else if (command[i].size() > 3 && command[i].compare(0, 3, "-MF") == 0)
      depFile = command[i].substr(3);
  }
  if (depFile.empty() || sources.empty())
    return;
  auto buffer = llvm::MemoryBuffer::getFile(depFile);
  if (!buffer)
    return;
  std::string text = (*buffer)->getBuffer().str();
  bool changed = false;
  for (const auto &st : sources) {
    if (st.first.empty())
      continue;
    for (size_t pos = text.find(st.first); pos != std::string::npos;
         pos = text.find(st.first, pos + st.second.size())) {
      text.replace(pos, st.first.size(), st.second);
      changed = true;
    }
  }
  if (!changed)
    return;
  std::error_code EC;
  llvm::raw_fd_ostream out(depFile, EC);
  if (!EC)
    out << text;
}

static llvm::cl::OptionCategory Tooling("paras-expfinder");

static llvm::cl::opt<bool>
    VersionOption("pversion", llvm::cl::desc("Display version information"),
                  llvm::cl::init(false), llvm::cl::cat(Tooling));

static llvm::cl::opt<bool>
    OnlyTransform("otf", llvm::cl::desc("Only transform the code"),
                  llvm::cl::init(false), llvm::cl::cat(Tooling));

static llvm::cl::opt<std::string>
    WriteToFile("outfile", llvm::cl::desc("Specify an output file"),
                llvm::cl::value_desc("filename"), llvm::cl::cat(Tooling));

class ParasFrontendAction : public clang::ASTFrontendAction {
private:
  clang::Rewriter rewriter;
  std::vector<std::string> compilerFlags;
  std::vector<std::string> bkend_target;

  struct TempFileGuard {
    std::string Path;
    bool Keep = false;
    TempFileGuard(std::string p) : Path(std::move(p)) {}
    ~TempFileGuard() {
      llvm::outs() << "[TempFileGuard] Removing: " << Path << "\n";
    }
    void release() { Keep = true; }
  };

  void compileTransformedCode(std::string tempFileName) {
    std::vector<std::string> args;
    args.push_back("clang++-20-tests");
    args.push_back(tempFileName);
    for (const auto &f : compilerFlags)
      args.push_back(f);

    TempFileGuard guard(tempFileName);

    std::string Program = "clang++-20";
    int ExitCode;
    std::vector<llvm::StringRef> ArgRefs;
    ArgRefs.reserve(args.size());
    for (const auto &s : args)
      ArgRefs.emplace_back(s);

    ExitCode = llvm::sys::ExecuteAndWait(
        Program, llvm::ArrayRef<llvm::StringRef>(ArgRefs), std::nullopt, {}, 0,
        0);

    if (ExitCode != 0) {
      llvm::errs() << Program << " returned non-zero exit code: " << ExitCode
                   << "\n";
      return;
    } else
      llvm::outs() << Program << " succeeded.\n";

    guard.release();
  }

public:
  ParasFrontendAction() {}

  ParasFrontendAction(const std::vector<std::string> &cf,
                      std::vector<std::string> &bkend_target)
      : compilerFlags(cf), bkend_target(bkend_target) {}

  void ExecuteAction() override { clang::ASTFrontendAction::ExecuteAction(); }

  void EndSourceFileAction() override {
    auto &SM = rewriter.getSourceMgr();
    clang::FileID mainID = SM.getMainFileID();

    std::string updatedFileContents;
    llvm::raw_string_ostream updatedFileStream(updatedFileContents);

    rewriter.getEditBuffer(mainID).write(updatedFileStream);

    for (auto it = rewriter.buffer_begin(); it != rewriter.buffer_end(); ++it) {
      clang::FileID FID = it->first;
      if (FID == mainID)
        continue;

      auto fileRef = SM.getFileEntryRefForID(FID);
      if (!fileRef)
        continue;

      std::string originalPath = fileRef->getName().str();

      const std::string parasIncludeStr =
          absoluteNormalized(std::string(PARAS_INSTALL_PREFIX) + "/include");
      const std::string headerPathStr = absoluteNormalized(originalPath);

      if (!parasIncludeStr.empty() && !headerPathStr.empty()) {
        const std::string prefix = parasIncludeStr + "/";

        if (headerPathStr == parasIncludeStr ||
            headerPathStr.compare(0, prefix.size(), prefix) == 0) {
          if (parasVerbose())
            llvm::outs() << "[ParaS] skipping runtime-header rewrite: "
                         << headerPathStr << "\n";
          continue;
        }
      }

      if (std::string absolutePath = absoluteNormalized(originalPath);
          !absolutePath.empty())
        originalPath = absolutePath;

      llvm::SmallString<128> rewrittenPathSV;
      std::error_code EC = llvm::sys::fs::createTemporaryFile(
          "paras_hdr", "hpp", rewrittenPathSV);
      if (EC) {
        llvm::errs() << "parascc: cannot create rewritten header for "
                     << originalPath << ": " << EC.message() << "\n";
        continue;
      }

      std::string rewrittenContents;
      llvm::raw_string_ostream rewrittenStream(rewrittenContents);
      it->second.write(rewrittenStream);
      rewrittenStream.flush();

      llvm::raw_fd_ostream rewrittenFile(rewrittenPathSV, EC);
      if (EC) {
        llvm::errs() << "parascc: cannot write rewritten header for "
                     << originalPath << ": " << EC.message() << "\n";
        continue;
      }
      rewrittenFile << rewrittenContents;
      rewrittenFile.close();

      std::string rewrittenPath(rewrittenPathSV.str());

      auto existing =
          std::find_if(rewrittenHeaders.begin(), rewrittenHeaders.end(),
                       [&](const ParaSRewrittenHeader &H) {
                         return H.originalPath == originalPath;
                       });
      if (existing != rewrittenHeaders.end()) {
        existing->rewrittenPath = rewrittenPath;
      } else {
        rewrittenHeaders.push_back({originalPath, rewrittenPath});
      }

      markForDeletion.push_back(rewrittenPath);
      if (parasVerbose())
        llvm::outs() << "[ParaS] rewrote header: " << originalPath << " -> "
                     << rewrittenPath << "\n";
    }

    if (!bkend_target[0].empty()) {
      std::string back_end = bkend_target[0];
      std::string tar_arch = bkend_target[1];
    }

    if (!WriteToFile.empty()) {
      std::error_code EC;
      llvm::raw_fd_ostream outfile(GlobalOutFile, EC);
      outfile << updatedFileContents;
      return;
    }

    updatedFileStream.flush();
    if (OnlyTransform) {
      llvm::outs() << "\n=========== Transformed code =========== \n "
                   << updatedFileContents << "\n";
      return;
    }

    std::error_code EC;
    std::string tempFile = transformedFileNameFor(getCurrentFile().str());
    if (tempFile.empty()) {
      llvm::SmallString<128> tempPathSV;
      if ((EC = llvm::sys::fs::createTemporaryFile("paras_tmp", "cpp",
                                                   tempPathSV))) {
        llvm::errs() << "Issue with creating temp file: " << EC.message()
                     << "\n";
        return;
      }
      tempFile = std::string(tempPathSV.str());
    }

    llvm::raw_fd_ostream outFile(tempFile, EC);
    if (EC) {
      llvm::errs() << "Issue with creating " << tempFile << "\n";
      llvm::errs() << "Exited with error code: " << EC.message() << "\n";
      return;
    }
    outFile << updatedFileContents;
    outFile.flush();
    outFile.close();

    transformedSourceFiles.push_back(tempFile);
    markForDeletion.push_back(tempFile);
  }

  std::unique_ptr<clang::ASTConsumer>
  CreateASTConsumer(clang::CompilerInstance &CI,
                    llvm::StringRef infile) override {
    rewriter.setSourceMgr(CI.getSourceManager(), CI.getLangOpts());
    return std::make_unique<ParaSConsumer>(rewriter, bkend_target);
  }
};

class ParasFrontendActionFactory
    : public clang::tooling::FrontendActionFactory {
private:
  std::vector<std::string> flags;
  std::vector<std::string> bkend_target;

public:
  ParasFrontendActionFactory(const std::vector<std::string> &F,
                             const std::vector<std::string> &bkend_target)
      : flags(F), bkend_target(bkend_target) {}

  std::unique_ptr<clang::FrontendAction> create() override {
    return std::make_unique<ParasFrontendAction>(flags, bkend_target);
  }
};

std::vector<std::vector<std::string>> parseCommandLineArgs(int argc,
                                                           const char **argv) {
  std::vector<std::vector<std::string>> result(4);
  std::vector<std::string> args;

  std::string parasLibPath = PARAS_INSTALL_PREFIX + std::string("/lib/");
  std::string parasIncludePath =
      PARAS_INSTALL_PREFIX + std::string("/include/");

  bool have_cpp = false, have_ofile = false;

  for (int i = 0; i < argc; i++) {
    args.push_back(argv[i]);
  }

  if (std::string(PARAS_GCC_TOOLCHAIN).size() &&
      std::none_of(args.begin(), args.end(), [](const std::string &a) {
        return a.rfind("--gcc-toolchain", 0) == 0;
      }))
    args.push_back(std::string("--gcc-toolchain=") + PARAS_GCC_TOOLCHAIN);

#ifndef PARAS_BUFFERS_DEFAULT
#define PARAS_BUFFERS_DEFAULT 0
#endif
  if (std::none_of(args.begin(), args.end(), [](const std::string &a) {
        return a.rfind("-DPARAS_BUFFERS", 0) == 0 ||
               a.rfind("-UPARAS_BUFFERS", 0) == 0;
      }))
    args.push_back(PARAS_BUFFERS_DEFAULT ? "-DPARAS_BUFFERS=1"
                                         : "-DPARAS_BUFFERS=0");

  std::vector<std::string> bkend_target(4);
  bool found = false;
  bool llvmResDirFound = false;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "-resource-dir")
      llvmResDirFound = true;
    if (args[i] == "-parasdevice") {
      if (found) {
        std::cerr << "Error: multiple -parasdevice options not allowed\n";
        exit(1);
      }
      found = true;
      if (i + 1 < args.size()) {
        std::string value = args[i + 1];
        size_t pos = value.find(':');
        if (pos == std::string::npos) {
          std::cerr << "Error: -parasdevice requires format <backend>:<arch>\n";
          exit(1);
        }

        std::string backend = value.substr(0, pos);
        std::string arch = value.substr(pos + 1);

        if (backend != "cuda" && backend != "hip") {
          std::cerr << "Error: backend must be 'cuda' or 'hip', got '"
                    << backend << "'\n";
          exit(1);
        }
        if (arch.empty()) {
          std::cerr << "Error: architecture part cannot be empty\n";
          exit(1);
        }
        args.push_back(backend == "hip" ? "-DPARASDEVICE=2"
                                        : "-DPARASDEVICE=1");
        args.push_back("-DPARAS_OFFLOAD_ARCH=\"" + arch + "\"");
        bkend_target[0] = backend;
        bkend_target[1] = arch;
        args.erase(args.begin() + i, args.begin() + i + 2);
        i--;
      }
    }
  }

  auto endsWith = [](const std::string &str,
                     const std::string &suffix) -> bool {
    if (str.length() < suffix.length())
      return false;
    return str.compare(str.length() - suffix.length(), suffix.length(),
                       suffix) == 0;
  };

  std::string outfile_flag;

  for (int i = 0; i < args.size(); i++) {
    const std::string &arg = args[i];
    if (arg.rfind("--outfile=", 0) == 0) {
      outfile_flag = arg.substr(strlen("--outfile="));
      GlobalOutFile = outfile_flag;
      args.erase(args.begin() + i);
      i--;
      continue;
    }
    if (arg == "--outfile") {
      if (i + 1 < args.size()) {
        outfile_flag = args[i + 1];
        GlobalOutFile = outfile_flag;

        args.erase(args.begin() + i);
        args.erase(args.begin() + i);
        i--;
      }
      continue;
    }
  }

  std::vector<std::string> sourceFiles;
  std::vector<std::string> preprocessedSourceFiles;

  for (size_t i = 1; i < args.size(); ++i) {
    if (isCppSourceFile(args[i]))
      sourceFiles.push_back(args[i]);
  }

  std::vector<std::string> originalSourceDirs;
  for (const auto &sourceFile : sourceFiles) {
    const std::string absSource = absoluteNormalized(sourceFile);
    if (absSource.empty())
      continue;

    std::string sourceDir =
        std::string(llvm::sys::path::parent_path(absSource));
    if (!sourceDir.empty() &&
        std::find(originalSourceDirs.begin(), originalSourceDirs.end(),
                  sourceDir) == originalSourceDirs.end()) {
      originalSourceDirs.push_back(std::move(sourceDir));
    }
  }

  for (const auto &sourceFile : sourceFiles) {
    std::string ppoutputfile = preprocessor::generate_output_filename();
    preprocessor::process_file(sourceFile, ppoutputfile, bkend_target);
    preprocessedSourceFiles.push_back(ppoutputfile);
    markForDeletion.push_back(ppoutputfile);
    ppToOriginalSource[ppoutputfile] = sourceFile;
  }

  std::vector<std::string> row0, row1, row2;
  row0.push_back(args[0]);

  for (const auto &ppSource : preprocessedSourceFiles)
    row0.push_back(ppSource);

  if (sourceFiles.empty())
    is_link_only = true;

  std::vector<std::string> tool_flags;
  for (size_t i = 1; i < args.size();) {
    if (args[i] == "-h" || args[i] == "--pversion" || args[i] == "--otf") {
      tool_flags.push_back(args[i]);
      args.erase(args.begin() + i);
    } else {
      ++i;
    }
  }

  if (!outfile_flag.empty()) {
    tool_flags.push_back("--outfile");
    tool_flags.push_back(outfile_flag);
  }

  row0.insert(row0.end(), tool_flags.begin(), tool_flags.end());
  row0.push_back("--");
  for (const auto &sourceDir : originalSourceDirs) {
    row0.push_back("-iquote");
    row0.push_back(sourceDir);
  }

  if (found) {
    row0.push_back("-x");
    row0.push_back(bkend_target[0]);
    row0.push_back("--offload-arch=" + bkend_target[1]);

    if (bkend_target[0] == "cuda" || bkend_target[0] == "hip")
      row0.push_back("--cuda-host-only");

    if ((bkend_target[0] == "cuda" || bkend_target[0] == "hip") &&
        !std::getenv("PARAS_ANALYSIS_HOST_VIEW"))
      row0.push_back("-D__SYCL_DEVICE_ONLY__=1");
  }

  if (!llvmResDirFound) {
    std::string cmd = executor::base_compiler() + " --print-resource-dir";
    const char *cmd_str = cmd.c_str();
    FILE *pipe = popen(cmd_str, "r");
    if (!pipe) {
      llvm::errs() << "WARNING: Unable to get the LLVM Resource Directory\n";
    }
    std::string result;
    char chunk[128];
    while (fgets(chunk, sizeof(chunk), pipe)) {
      result += chunk;
    }
    int status = pclose(pipe);
    if (status == -1) {
      llvm::errs() << "WARNING: Unable to get the LLVM Resource Directory\n";
    }
    if (!result.empty() && result.back() == '\n')
      result.pop_back();
    row0.push_back("-resource-dir");
    row0.push_back(result);
    bkend_target[2] = result;
  }

  row0.push_back("-I");
  row0.push_back(parasIncludePath);

  for (int i = 1; i < args.size(); i++) {
    const std::string &current = args[i];
    if (isCppSourceFile(current)) {
      have_cpp = true;
      continue;
    }
    if (endsWith(current, ".o")) {
      have_ofile = true;
    }

    row0.push_back(current);
    row1.push_back(current);
    row2.push_back(current);
  }

  if (!have_cpp && have_ofile) {
    is_link_only = true;
  }

  finalCompilerArgs.assign(args.begin() + 1, args.end());
  finalCompilerArgs.push_back("-I");
  finalCompilerArgs.push_back(parasIncludePath);

  for (const auto &sourceDir : originalSourceDirs) {
    finalCompilerArgs.push_back("-iquote");
    finalCompilerArgs.push_back(sourceDir);
  }

  row2.push_back("-I");
  row2.push_back(parasIncludePath);

  for (const auto &sourceDir : originalSourceDirs) {
    row2.push_back("-iquote");
    row2.push_back(sourceDir);
  }

  if (is_link_only)
    bkend_target[3] = "is_link_only";

  result[0] = row0;
  result[1] = row1;
  result[2] = row2;
  result[3] = bkend_target;

  return result;
}

int main(int argc, const char **argv) {
  executor::remember_ignored_signals();
  llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
  std::atexit(cleanupTempFiles);
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--pversion" || a == "-pversion") {
      llvm::outs() << "Paras Driver version 1.0.0 (LLVM/Clang v"
                   << LLVM_VERSION_STRING << ")\n";
      return 0;
    }
    if (a == "--print-base-compiler" || a == "-print-base-compiler") {
      llvm::outs() << executor::base_compiler() << "\n";
      return 0;
    }
  }
  std::vector<std::vector<std::string>> compilerFlags =
      parseCommandLineArgs(argc, argv);
  if (is_link_only) {
    compilerFlags[1].push_back("-L");
    std::string libpath = PARAS_INSTALL_PREFIX + std::string("/lib/");
    compilerFlags[1].push_back(libpath);
    compilerFlags[1].push_back("-lDeviceDiscoveryModule");
    return executor::executor(compilerFlags[1], compilerFlags[3]);
  }

  const char **fakeargs = new const char *[compilerFlags[0].size() + 1];
  for (size_t i = 0; i < compilerFlags[0].size(); i++)
    fakeargs[i] = compilerFlags[0][i].c_str();
  fakeargs[compilerFlags[0].size()] = nullptr;
  int fakeargc = compilerFlags[0].size();

  auto ExpectedParser = clang::tooling::CommonOptionsParser::create(
      fakeargc, fakeargs, Tooling, llvm::cl::ZeroOrMore);
  if (!ExpectedParser) {
    llvm::outs() << llvm::toString(ExpectedParser.takeError()) << "\n";
    return -1;
  }

  if (VersionOption) {
    llvm::outs() << "Paras Driver version 1.0.0 (LLVM/Clang v"
                 << LLVM_VERSION_STRING << ")\n";
    return 0;
  }

  clang::tooling::CommonOptionsParser &options = ExpectedParser.get();
  clang::tooling::ClangTool tool(options.getCompilations(),
                                 options.getSourcePathList());

  const bool gpuBackend = !compilerFlags[3][0].empty();
  clang::IgnoringDiagConsumer ignorePreparseDiags;
  if (gpuBackend && !std::getenv("PARAS_SHOW_PREPARSE_DIAGS"))
    tool.setDiagnosticConsumer(&ignorePreparseDiags);

  int transformStatus = tool.run(std::make_unique<ParasFrontendActionFactory>(
                                     compilerFlags[2], compilerFlags[3])
                                     .get());
  const size_t sourceCount = std::count_if(
      finalCompilerArgs.begin(), finalCompilerArgs.end(), isCppSourceFile);
  if (transformStatus != 0 &&
      !(gpuBackend && transformedSourceFiles.size() == sourceCount))
    return transformStatus;

  if (OnlyTransform || !WriteToFile.empty())
    return 0;

  size_t transformedIndex = 0;
  std::vector<std::string> finalCommand;
  finalCommand.reserve(finalCompilerArgs.size());

  std::vector<std::pair<std::string, std::string>> sourceForTransformed;
  for (const auto &arg : finalCompilerArgs) {
    if (isCppSourceFile(arg)) {
      if (transformedIndex >= transformedSourceFiles.size()) {
        llvm::errs()
            << "parascc: internal error: missing transformed source for " << arg
            << "\n";
        return 1;
      }
      std::string original = absoluteNormalized(arg);
      sourceForTransformed.emplace_back(
          transformedSourceFiles[transformedIndex],
          original.empty() ? arg : original);
      finalCommand.push_back(transformedSourceFiles[transformedIndex++]);
    } else {
      finalCommand.push_back(arg);
    }
  }

  if (transformedIndex != transformedSourceFiles.size()) {
    llvm::errs()
        << "parascc: internal error: transformed source count mismatch\n";
    return 1;
  }

  std::string overlayPath = createVFSOverlay();
  if (!overlayPath.empty()) {
    finalCommand.push_back("-ivfsoverlay");
    finalCommand.push_back(overlayPath);
    if (parasVerbose())
      llvm::outs() << "[ParaS] using rewritten-header VFS overlay: "
                   << overlayPath << "\n";
  }

  const int rc = executor::executor(finalCommand, compilerFlags[3]);
  if (rc == 0)
    fixDependencyFile(finalCommand, sourceForTransformed);
  return rc;
}

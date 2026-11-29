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

#include "paras/ParaSConsumer.hpp"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTTypeTraits.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/TemplateBase.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Basic/FileEntry.h"
#include "clang/Basic/OpenACCKinds.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Lexer.h"
#include "clang/Rewrite/Core/Rewriter.h"

using namespace clang::ast_matchers;

std::unordered_set<std::string> SubmitFunctionCallback::ProcessedFiles;
std::unordered_set<std::string> SubmitFunctionCallback::ProcessedCallSites;
std::unordered_set<std::string> ParallelForFunctionCallback::ProcessedFiles;

ParaSConsumer::ParaSConsumer(clang::Rewriter &r,
                             clang::Rewriter &headerRewriter,
                             std::vector<std::string> backend_target)
    : pf_callback(r), s_callback(r, backend_target), qh_callback(r),
      fph_callback(r), vdr_callback(r, backend_target),
      lambda_callback(r, headerRewriter, backend_target), rewriter_(r),
      backend_target_(backend_target) {

  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::callExpr(clang::ast_matchers::callee(
              clang::ast_matchers::memberExpr(
                  clang::ast_matchers::member(
                      clang::ast_matchers::hasName("sycl::queue::submit")))
                  .bind("memberexpr"))))
          .bind("submitCall"),
      &s_callback);

  matchers.addMatcher(
      traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          callExpr(
              callee(memberExpr(member(hasName("sycl::queue::submit")))
                         .bind("memberexpr-pf")),
              hasArgument(
                  0,
                  lambdaExpr(hasDescendant(
                      callExpr(
                          callee(functionDecl(
                              hasName("sycl::handler::parallel_for"))),
                          anyOf(
                              hasArgument(
                                  0, hasType(classTemplateSpecializationDecl(
                                         hasName("sycl::range"),
                                         hasTemplateArgument(
                                             0, templateArgument().bind(
                                                    "rangeDim"))))),
                              // cgh.parallel_for(sycl::nd_range<N>(...), func)
                              hasArgument(
                                  0, hasType(classTemplateSpecializationDecl(
                                         hasName("sycl::nd_range"),
                                         hasTemplateArgument(
                                             0, templateArgument().bind(
                                                    "rangeDim")))))))
                          .bind("parallelforCall"))))))
          .bind("submit-with-parallelfor"),
      &s_callback);

  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::varDecl(
              clang::ast_matchers::hasType(clang::ast_matchers::cxxRecordDecl(
                  clang::ast_matchers::hasName("sycl::queue")))))
          .bind("vardecl-1"),
      &vdr_callback);

  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::varDecl(clang::ast_matchers::hasType(
              clang::ast_matchers::references(clang::ast_matchers::qualType(
                  clang::ast_matchers::hasDeclaration(
                      clang::ast_matchers::recordDecl(
                          clang::ast_matchers::matchesName("sycl::queue"))))))))
          .bind("vardecl-2"),
      &vdr_callback);
  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::fieldDecl(
              clang::ast_matchers::hasType(
                  clang::ast_matchers::qualType(clang::ast_matchers::anyOf(
                      clang::ast_matchers::hasUnqualifiedDesugaredType(
                          clang::ast_matchers::recordType(
                              clang::ast_matchers::hasDeclaration(
                                  clang::ast_matchers::cxxRecordDecl(
                                      clang::ast_matchers::hasName(
                                          "sycl::queue"))))),
                      clang::ast_matchers::references(
                          clang::ast_matchers::hasUnqualifiedDesugaredType(
                              clang::ast_matchers::recordType(
                                  clang::ast_matchers::hasDeclaration(
                                      clang::ast_matchers::cxxRecordDecl(
                                          clang::ast_matchers::hasName(
                                              "sycl::queue"))))))))))
              .bind("vardecl-4")),
      &vdr_callback);

  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::fieldDecl(
              clang::ast_matchers::hasType(
                  clang::ast_matchers::qualType(clang::ast_matchers::pointsTo(
                      clang::ast_matchers::hasUnqualifiedDesugaredType(
                          clang::ast_matchers::recordType(
                              clang::ast_matchers::hasDeclaration(
                                  clang::ast_matchers::cxxRecordDecl(
                                      clang::ast_matchers::hasName(
                                          "sycl::queue")))))))))
              .bind("fielddecl-3")),
      &vdr_callback);
  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::functionDecl(
              clang::ast_matchers::returns(
                  clang::ast_matchers::qualType(clang::ast_matchers::anyOf(
                      clang::ast_matchers::hasUnqualifiedDesugaredType(
                          clang::ast_matchers::recordType(
                              clang::ast_matchers::hasDeclaration(
                                  clang::ast_matchers::cxxRecordDecl(
                                      clang::ast_matchers::hasName(
                                          "sycl::queue"))))),
                      clang::ast_matchers::references(
                          clang::ast_matchers::hasUnqualifiedDesugaredType(
                              clang::ast_matchers::recordType(
                                  clang::ast_matchers::hasDeclaration(
                                      clang::ast_matchers::cxxRecordDecl(
                                          clang::ast_matchers::hasName(
                                              "sycl::queue"))))))))))
              .bind("vardecl-5")),
      &vdr_callback);
  matchers.addMatcher(
      clang::ast_matchers::traverse(
          clang::TK_IgnoreUnlessSpelledInSource,
          clang::ast_matchers::varDecl(
              clang::ast_matchers::hasType(
                  clang::ast_matchers::qualType(clang::ast_matchers::pointsTo(
                      clang::ast_matchers::hasUnqualifiedDesugaredType(
                          clang::ast_matchers::recordType(
                              clang::ast_matchers::hasDeclaration(
                                  clang::ast_matchers::cxxRecordDecl(
                                      clang::ast_matchers::hasName(
                                          "sycl::queue")))))))))
              .bind("vardecl-6")),
      &vdr_callback);
  matchers.addMatcher(clang::ast_matchers::traverse(
                          clang::TK_IgnoreUnlessSpelledInSource,
                          clang::ast_matchers::cxxNewExpr().bind("new-queue")),
                      &vdr_callback);

  matchers.addMatcher(
      clang::ast_matchers::cxxConstructExpr(
          clang::ast_matchers::hasDeclaration(
              clang::ast_matchers::cxxConstructorDecl(
                  clang::ast_matchers::isCopyConstructor(),
                  clang::ast_matchers::ofClass(
                      clang::ast_matchers::cxxRecordDecl(
                          clang::ast_matchers::hasName("sycl::queue"))))))
          .bind("queue-copy-construct"),
      &vdr_callback);

  matchers.addMatcher(
      callExpr(callee(functionDecl(hasName("sycl::handler::parallel_for"))),
               hasArgument(1, expr().bind("paras-kernel-callable")))
          .bind("paras-parallel-for"),
      &lambda_callback);

  const auto syclVecType = qualType(hasCanonicalType(recordType(hasDeclaration(
      classTemplateSpecializationDecl(hasName("::sycl::vec"))))));
  matchers.addMatcher(
      returnStmt(
          forFunction(functionDecl(returns(syclVecType)).bind("vec-braced-fn")))
          .bind("vec-braced-return"),
      &vdr_callback);
  matchers.addMatcher(varDecl(hasType(syclVecType), hasInitializer(expr()))
                          .bind("vec-braced-var"),
                      &vdr_callback);

  matchers.addMatcher(
      cxxMemberCallExpr(
          callee(
              cxxMethodDecl(hasAnyName("wait", "wait_and_throw"),
                            ofClass(cxxRecordDecl(hasName("::sycl::event"))))),
          onImplicitObjectArgument(ignoringImplicit(ignoringParens(
              cxxMemberCallExpr(
                  callee(cxxMethodDecl(
                      hasName("submit"),
                      ofClass(cxxRecordDecl(hasName("::sycl::queue"))))))
                  .bind("submit-result-call")))))
          .bind("submit-result-wait"),
      &s_callback);
}

void ParaSConsumer::HandleTranslationUnit(clang::ASTContext &context) {
  matchers.matchAST(context);

  if (!backend_target_.empty() &&
      (backend_target_[0] == "cuda" || backend_target_[0] == "hip"))
    markKernelReachableFunctions(context, rewriter_);
}
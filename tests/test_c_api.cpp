// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <spfft/errors.h>
#include <spfft/spfft.h>

#include "test_util.hpp"

#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

struct CAllocState {
  int allocs = 0;
  int deallocs = 0;
};

void* c_alloc_cb(size_t size, size_t alignment, SpfftMemoryType /*memory_type*/,
                 void* /*gpu_stream*/, void* user_data) {
  auto* st = static_cast<CAllocState*>(user_data);
  ++st->allocs;
  const size_t eff = alignment > sizeof(void*) ? alignment : sizeof(void*);
  const size_t rounded = ((size + eff - 1) / eff) * eff;
  return std::aligned_alloc(eff, rounded);
}

void c_dealloc_cb(void* ptr, size_t /*size*/, size_t /*alignment*/, SpfftMemoryType /*memory_type*/,
                  void* /*gpu_stream*/, void* user_data) {
  if (!ptr) return;
  auto* st = static_cast<CAllocState*>(user_data);
  ++st->deallocs;
  std::free(ptr);
}

TEST(CApi, VersionCapabilitiesAndErrors) {
  const SpfftVersion ver = spfft_version();
  EXPECT_EQ(ver.major, SPFFT_VERSION_MAJOR);
  EXPECT_EQ(ver.minor, SPFFT_VERSION_MINOR);
  EXPECT_EQ(ver.patch, SPFFT_VERSION_PATCH);
#ifdef SPFFT_GPU
  EXPECT_EQ(spfft_has_gpu(), 1);
  EXPECT_EQ(spfft_has_gpu_device(), spfft::has_gpu_device() ? 1 : 0);
#else
  EXPECT_EQ(spfft_has_gpu(), 0);
  EXPECT_FALSE(spfft::has_gpu_device());
  EXPECT_EQ(spfft_has_gpu_device(), 0);
#endif
#ifdef SPFFT_MPI
  EXPECT_EQ(spfft_has_mpi(), 1);
#else
  EXPECT_EQ(spfft_has_mpi(), 0);
#endif

  for (int e = 0; e <= 12; ++e) {
    const char* s = spfft_error_string(static_cast<SpfftError>(e));
    ASSERT_NE(s, nullptr);
    EXPECT_GT(std::strlen(s), 0u);
  }

  // NULL destroy no-ops
  EXPECT_EQ(spfft_comm_destroy(nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_destroy(nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(nullptr), SPFFT_SUCCESS);

  // NULL communicator error handling
  int32_t dummy = 0;
  EXPECT_EQ(spfft_comm_rank(nullptr, &dummy), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_comm_size(nullptr, &dummy), SPFFT_INPUT_ERROR);
  SpfftPlan3DSparseC2CDouble dp = reinterpret_cast<SpfftPlan3DSparseC2CDouble>(0x1);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_create_distributed(&dp, nullptr, 4, 4, 4, 4, 0, nullptr,
                                                               nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(dp, nullptr);
}

TEST(CApi, OptionsAndAllocator) {
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");

  EXPECT_EQ(spfft_options_set_num_threads(opts, 0), SPFFT_INPUT_ERROR);
  EXPECT_GT(std::strlen(spfft_last_error_message()), 0u);

  int32_t nt = 77;
  int has_val = -1;
  EXPECT_EQ(spfft_options_num_threads(opts, &nt, &has_val), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(nt, 77);  // unmodified when has_value == 0

  EXPECT_EQ(spfft_options_set_num_threads(opts, 2), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_num_threads(opts, &nt, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(nt, 2);

  EXPECT_EQ(spfft_options_clear_num_threads(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_num_threads(opts, &nt, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  SpfftProcessingUnit pu = SPFFT_PU_GPU;
  EXPECT_EQ(spfft_options_processing_unit(opts, &pu), SPFFT_SUCCESS);
  EXPECT_EQ(pu, SPFFT_PU_AUTO);
  EXPECT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_processing_unit(opts, &pu), SPFFT_SUCCESS);
  EXPECT_EQ(pu, SPFFT_PU_HOST);

  CAllocState alloc_state;
  SpfftAllocator bad_alloc{c_alloc_cb, nullptr, &alloc_state};
  EXPECT_EQ(spfft_options_set_allocator(opts, &bad_alloc), SPFFT_INPUT_ERROR);

  SpfftAllocator c_alloc{c_alloc_cb, c_dealloc_cb, &alloc_state};
  EXPECT_EQ(spfft_options_set_allocator(opts, &c_alloc), SPFFT_SUCCESS);
  SpfftAllocator queried_alloc{};
  EXPECT_EQ(spfft_options_allocator(opts, &queried_alloc, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(queried_alloc.user_data, &alloc_state);

  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

TEST(CApi, Plan3DSparseC2CDoubleAndFloat) {
  const int dx = 12, dy = 14, dz = 10, batch = 2;
  auto c2c_idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 0.6, true, true);
  const int32_t c2c_n = static_cast<int32_t>(c2c_idx.size() / 3);

  CAllocState alloc_state;
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  SpfftAllocator c_alloc{c_alloc_cb, c_dealloc_cb, &alloc_state};
  ASSERT_EQ(spfft_options_set_allocator(opts, &c_alloc), SPFFT_SUCCESS);

  // Failing create must set *plan = NULL
  SpfftPlan3DSparseC2CDouble plan_c2c = reinterpret_cast<SpfftPlan3DSparseC2CDouble>(0x1);
  EXPECT_EQ(
      spfft_plan_3d_sparse_c2c_double_create(&plan_c2c, 0, dy, dz, c2c_n, c2c_idx.data(), opts),
      SPFFT_INPUT_ERROR);
  EXPECT_EQ(plan_c2c, nullptr);

  ASSERT_EQ(
      spfft_plan_3d_sparse_c2c_double_create(&plan_c2c, dx, dy, dz, c2c_n, c2c_idx.data(), opts),
      SPFFT_SUCCESS);
  ASSERT_NE(plan_c2c, nullptr);

  int32_t q_x = 0, q_y = 0, q_z = 0, q_zl = 0, q_zo = -1, q_nl = 0, q_nt = 0;
  int64_t q_ng = 0;
  size_t q_space = 0, q_sparse = 0;
  SpfftProcessingUnit pu = SPFFT_PU_GPU;
  SpfftComm q_comm = reinterpret_cast<SpfftComm>(0x1);
  int has_val = -1;

  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_dim_x(plan_c2c, &q_x), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_dim_y(plan_c2c, &q_y), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_dim_z(plan_c2c, &q_z), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_dim_z_local(plan_c2c, &q_zl), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_local_z_offset(plan_c2c, &q_zo), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_num_local_elements(plan_c2c, &q_nl), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_num_global_elements(plan_c2c, &q_ng), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_dense_buffer_size(plan_c2c, batch, &q_space),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_sparse_buffer_size(plan_c2c, batch, &q_sparse),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_processing_unit(plan_c2c, &pu), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_num_threads(plan_c2c, &q_nt), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_communicator(plan_c2c, &q_comm, &has_val),
            SPFFT_SUCCESS);

  EXPECT_EQ(q_x, dx);
  EXPECT_EQ(q_y, dy);
  EXPECT_EQ(q_z, dz);
  EXPECT_EQ(q_zl, dz);
  EXPECT_EQ(q_zo, 0);
  EXPECT_EQ(q_nl, c2c_n);
  EXPECT_EQ(q_ng, c2c_n);
  EXPECT_EQ(q_space, static_cast<size_t>(batch * dx * dy * dz));
  EXPECT_EQ(q_sparse, static_cast<size_t>(batch * c2c_n));
  EXPECT_EQ(pu, SPFFT_PU_HOST);
  EXPECT_GE(q_nt, 1);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(q_comm, reinterpret_cast<SpfftComm>(0x1));

  std::vector<double> c2c_sparse(2 * q_sparse);
  for (size_t i = 0; i < c2c_sparse.size(); ++i) {
    c2c_sparse[i] = static_cast<double>(static_cast<int>(i % 13) - 6) * 0.25;
  }
  std::vector<double> c2c_space(2 * q_space);
  std::vector<double> c2c_back(2 * q_sparse);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_backward(plan_c2c, batch, c2c_sparse.data(),
                                                     c2c_space.data(), SPFFT_NO_SCALING),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_forward(plan_c2c, batch, c2c_space.data(),
                                                    c2c_back.data(), SPFFT_FULL_SCALING),
            SPFFT_SUCCESS);
  EXPECT_LT(test_util::rel_l2_error_complex(
                reinterpret_cast<const std::complex<double>*>(c2c_back.data()),
                reinterpret_cast<const std::complex<double>*>(c2c_sparse.data()), q_sparse),
            1e-12);
  EXPECT_GT(alloc_state.allocs, 0);
  EXPECT_EQ(alloc_state.allocs, alloc_state.deallocs);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(plan_c2c), SPFFT_SUCCESS);

  // Plan3DSparseC2C float with NULL opts
  SpfftPlan3DSparseC2CFloat pf = nullptr;
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_float_create(&pf, dx, dy, dz, c2c_n, c2c_idx.data(), nullptr),
            SPFFT_SUCCESS);
  size_t sp_sz = 0, sr_sz = 0;
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_dense_buffer_size(pf, 1, &sp_sz), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_sparse_buffer_size(pf, 1, &sr_sz), SPFFT_SUCCESS);
  std::vector<float> s_in(2 * sr_sz), g_out(2 * sp_sz), s_out(2 * sr_sz);
  for (size_t i = 0; i < s_in.size(); ++i) {
    s_in[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
  }
  EXPECT_EQ(
      spfft_plan_3d_sparse_c2c_float_backward(pf, 1, s_in.data(), g_out.data(), SPFFT_FULL_SCALING),
      SPFFT_SUCCESS);
  const auto* s_in_c = reinterpret_cast<const std::complex<float>*>(s_in.data());
  auto g_ref =
      test_util::ref_backward_c2c<float>(dx, dy, dz, c2c_idx, s_in_c, spfft::ScalingType::Full);
  EXPECT_LT(test_util::rel_l2_error_complex(
                reinterpret_cast<const std::complex<float>*>(g_out.data()), g_ref.data(), sp_sz),
            1e-5);
  EXPECT_EQ(
      spfft_plan_3d_sparse_c2c_float_forward(pf, 1, g_out.data(), s_out.data(), SPFFT_NO_SCALING),
      SPFFT_SUCCESS);
  for (size_t i = 0; i < s_in.size(); ++i) {
    EXPECT_NEAR(s_in[i], s_out[i], 1e-4f);
  }
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_destroy(pf), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

TEST(CApi, Plan3DSparseR2CDoubleAndFloat) {
  const int dx = 12, dy = 14, dz = 10;

  // Double
  {
    auto [r_idx, r_vals] =
        test_util::make_r2c_sphere_problem<double>(dx, dy, dz, 0.6, true, true, false, true);
    const int32_t r_n = static_cast<int32_t>(r_vals.size());
    SpfftPlan3DSparseR2CDouble prd = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_double_create(&prd, dx, dy, dz, r_n, r_idx.data(), nullptr),
              SPFFT_SUCCESS);
    size_t sp_sz = 0;
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_dense_buffer_size(prd, 1, &sp_sz), SPFFT_SUCCESS);
    std::vector<double> r_space(sp_sz);
    std::vector<std::complex<double>> r_out(r_vals.size());
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_backward(
                  prd, 1, reinterpret_cast<const double*>(r_vals.data()), r_space.data(),
                  SPFFT_NO_SCALING),
              SPFFT_SUCCESS);
    auto ref = test_util::ref_backward_r2c<double>(dx, dy, dz, r_idx, r_vals.data());
    EXPECT_LT(test_util::rel_l2_error_real(r_space.data(), ref.data(), sp_sz), 1e-12);
    EXPECT_EQ(
        spfft_plan_3d_sparse_r2c_double_forward(
            prd, 1, r_space.data(), reinterpret_cast<double*>(r_out.data()), SPFFT_FULL_SCALING),
        SPFFT_SUCCESS);
    EXPECT_LT(test_util::rel_l2_error_complex(r_out.data(), r_vals.data(), r_vals.size()), 1e-12);
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(prd), SPFFT_SUCCESS);
  }

  // Float
  {
    auto [r_idx, r_vals] =
        test_util::make_r2c_sphere_problem<float>(dx, dy, dz, 0.6, true, true, false, true);
    const int32_t r_n = static_cast<int32_t>(r_vals.size());
    SpfftPlan3DSparseR2CFloat prf = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_float_create(&prf, dx, dy, dz, r_n, r_idx.data(), nullptr),
              SPFFT_SUCCESS);
    size_t sp_sz = 0;
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_dense_buffer_size(prf, 1, &sp_sz), SPFFT_SUCCESS);
    std::vector<float> r_space(sp_sz);
    std::vector<std::complex<float>> r_out(r_vals.size());
    // Scale on the backward side instead.
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_backward(prf, 1,
                                                      reinterpret_cast<const float*>(r_vals.data()),
                                                      r_space.data(), SPFFT_FULL_SCALING),
              SPFFT_SUCCESS);
    auto ref = test_util::ref_backward_r2c<float>(dx, dy, dz, r_idx, r_vals.data(),
                                                  spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_real(r_space.data(), ref.data(), sp_sz), 1e-5);
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_forward(
                  prf, 1, r_space.data(), reinterpret_cast<float*>(r_out.data()), SPFFT_NO_SCALING),
              SPFFT_SUCCESS);
    std::vector<std::complex<double>> r_vals_d(r_vals.begin(), r_vals.end());
    EXPECT_LT(test_util::rel_l2_error_complex(r_out.data(), r_vals_d.data(), r_vals.size()), 1e-5);
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(prf), SPFFT_SUCCESS);
  }
}

TEST(CApi, BackwardMultiplyForwardAllVariants) {
  const int dx = 8, dy = 6, dz = 6;
  const int batch = 2;
  const std::size_t grid_n = static_cast<std::size_t>(dx) * dy * dz;

  // C2C double
  {
    auto idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 0.5, true, true);
    const auto n = static_cast<int32_t>(idx.size() / 3);
    SpfftPlan3DSparseC2CDouble plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create(&plan, dx, dy, dz, n, idx.data(), nullptr),
              SPFFT_SUCCESS);
    std::vector<double> in(2 * static_cast<std::size_t>(batch) * n, 0.5);
    std::vector<double> field(grid_n, 2.0);
    std::vector<double> out(in.size(), 0.0);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
                  plan, batch, in.data(), field.data(), out.data(), SPFFT_FULL_SCALING),
              SPFFT_SUCCESS);
    for (std::size_t i = 0; i < in.size(); ++i) {
      EXPECT_NEAR(out[i], 2.0 * in[i], 1e-12);
    }
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
                  nullptr, batch, in.data(), field.data(), out.data(), SPFFT_FULL_SCALING),
              SPFFT_INPUT_ERROR);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
                  plan, batch, in.data(), nullptr, out.data(), SPFFT_FULL_SCALING),
              SPFFT_INPUT_ERROR);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(plan), SPFFT_SUCCESS);
  }

  // C2C float
  {
    auto idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 0.5, true, true);
    const auto n = static_cast<int32_t>(idx.size() / 3);
    SpfftPlan3DSparseC2CFloat plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_float_create(&plan, dx, dy, dz, n, idx.data(), nullptr),
              SPFFT_SUCCESS);
    std::vector<float> in(2 * static_cast<std::size_t>(batch) * n, 0.5f);
    std::vector<float> field(grid_n, 3.0f);
    std::vector<float> out(in.size(), 0.0f);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_backward_multiply_forward(
                  plan, batch, in.data(), field.data(), out.data(), SPFFT_FULL_SCALING),
              SPFFT_SUCCESS);
    for (std::size_t i = 0; i < in.size(); ++i) {
      EXPECT_NEAR(out[i], 3.0f * in[i], 1e-4f);
    }
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_destroy(plan), SPFFT_SUCCESS);
  }

  // R2C double
  {
    auto [idx, vals] =
        test_util::make_r2c_sphere_problem<double>(dx, dy, dz, 0.5, true, true, false, true);
    const auto n = static_cast<int32_t>(vals.size());
    SpfftPlan3DSparseR2CDouble plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_double_create(&plan, dx, dy, dz, n, idx.data(), nullptr),
              SPFFT_SUCCESS);
    std::vector<double> field(grid_n, 2.5);
    std::vector<std::complex<double>> out(vals.size());
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_backward_multiply_forward(
                  plan, 1, reinterpret_cast<const double*>(vals.data()), field.data(),
                  reinterpret_cast<double*>(out.data()), SPFFT_FULL_SCALING),
              SPFFT_SUCCESS);
    for (std::size_t i = 0; i < vals.size(); ++i) {
      EXPECT_NEAR(out[i].real(), 2.5 * vals[i].real(), 1e-12);
      EXPECT_NEAR(out[i].imag(), 2.5 * vals[i].imag(), 1e-12);
    }
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(plan), SPFFT_SUCCESS);
  }

  // R2C float
  {
    auto [idx, vals] =
        test_util::make_r2c_sphere_problem<float>(dx, dy, dz, 0.5, true, true, false, true);
    const auto n = static_cast<int32_t>(vals.size());
    SpfftPlan3DSparseR2CFloat plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_float_create(&plan, dx, dy, dz, n, idx.data(), nullptr),
              SPFFT_SUCCESS);
    std::vector<float> field(grid_n, 1.5f);
    std::vector<std::complex<float>> out(vals.size());
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_backward_multiply_forward(
                  plan, 1, reinterpret_cast<const float*>(vals.data()), field.data(),
                  reinterpret_cast<float*>(out.data()), SPFFT_FULL_SCALING),
              SPFFT_SUCCESS);
    for (std::size_t i = 0; i < vals.size(); ++i) {
      EXPECT_NEAR(out[i].real(), 1.5f * vals[i].real(), 1e-4f);
      EXPECT_NEAR(out[i].imag(), 1.5f * vals[i].imag(), 1e-4f);
    }
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(plan), SPFFT_SUCCESS);
  }
}

TEST(CApi, ErrorStringsAreDistinct) {
  EXPECT_STREQ(spfft_error_string(SPFFT_SUCCESS), "Success");
  std::set<std::string> strings;
  for (int e = SPFFT_SUCCESS; e <= SPFFT_NOT_IMPLEMENTED_ERROR; ++e) {
    strings.insert(spfft_error_string(static_cast<SpfftError>(e)));
  }
  EXPECT_EQ(strings.size(), static_cast<std::size_t>(SPFFT_NOT_IMPLEMENTED_ERROR + 1));
  // Values outside the enum still return a valid string.
  EXPECT_STREQ(spfft_error_string(static_cast<SpfftError>(-1)), "Unknown error");
  EXPECT_STREQ(spfft_error_string(static_cast<SpfftError>(1000)), "Unknown error");
}

// Checks a single-output plan query: rejects a NULL plan and a NULL output (with an error
// message), and on success clears the error message and returns expected.
template <typename Plan, typename Out>
void expect_query(SpfftError (*query)(Plan, Out*), std::type_identity_t<Plan> plan, Out expected,
                  const char* name) {
  SCOPED_TRACE(name);
  Out out{};
  EXPECT_EQ(query(nullptr, &out), SPFFT_INPUT_ERROR);
  EXPECT_GT(std::strlen(spfft_last_error_message()), 0u);
  EXPECT_EQ(query(plan, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, &out), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");
  EXPECT_EQ(out, expected);
}

// Checks a buffer size query, where size is the expected size for one transform.
template <typename Plan>
void expect_buffer_size(SpfftError (*query)(Plan, int32_t, size_t*),
                        std::type_identity_t<Plan> plan, int32_t batch_size, size_t size,
                        const char* name) {
  SCOPED_TRACE(name);
  size_t out = 0;
  EXPECT_EQ(query(nullptr, batch_size, &out), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, batch_size, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, 0, &out), SPFFT_INPUT_ERROR);
  EXPECT_GT(std::strlen(spfft_last_error_message()), 0u);
  EXPECT_EQ(query(plan, 1, &out), SPFFT_SUCCESS);
  EXPECT_EQ(out, size);
  EXPECT_EQ(query(plan, batch_size, &out), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");
  EXPECT_EQ(out, static_cast<size_t>(batch_size) * size);
}

template <typename Plan>
void expect_no_communicator(SpfftError (*query)(Plan, SpfftComm*, int*),
                            std::type_identity_t<Plan> plan) {
  SpfftComm comm = nullptr;
  int has_value = -1;
  EXPECT_EQ(query(nullptr, &comm, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, nullptr, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, &comm, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(query(plan, &comm, &has_value), SPFFT_SUCCESS);
  EXPECT_EQ(has_value, 0);
  EXPECT_EQ(comm, nullptr);
}

// Checks every query function of a local host plan with prefix
// (e.g. spfft_plan_3d_sparse_c2c_float).
#define EXPECT_LOCAL_PLAN_QUERIES(prefix, plan, batch, dx, dy, dz, n)                    \
  do {                                                                                   \
    expect_query(prefix##_dim_x, plan, int32_t{dx}, "dim_x");                            \
    expect_query(prefix##_dim_y, plan, int32_t{dy}, "dim_y");                            \
    expect_query(prefix##_dim_z, plan, int32_t{dz}, "dim_z");                            \
    expect_query(prefix##_dim_z_local, plan, int32_t{dz}, "dim_z_local");                \
    expect_query(prefix##_local_z_offset, plan, int32_t{0}, "local_z_offset");           \
    expect_query(prefix##_num_local_elements, plan, int32_t{n}, "num_local_elements");   \
    expect_query(prefix##_num_global_elements, plan, int64_t{n}, "num_global_elements"); \
    expect_buffer_size(prefix##_dense_buffer_size, plan, batch,                          \
                       static_cast<size_t>((dx) * (dy) * (dz)), "dense_buffer_size");    \
    expect_buffer_size(prefix##_sparse_buffer_size, plan, batch, static_cast<size_t>(n), \
                       "sparse_buffer_size");                                            \
    expect_query(prefix##_processing_unit, plan, SPFFT_PU_HOST, "processing_unit");      \
    expect_query(prefix##_num_threads, plan, kExpectedThreads, "num_threads");           \
    expect_no_communicator(prefix##_communicator, plan);                                 \
  } while (false)

// Checks the argument validation of the transforms of plan with prefix, whose input and output
// buffers are in and out.
#define EXPECT_TRANSFORM_ARGUMENT_ERRORS(prefix, plan, batch, sparse, dense)                       \
  do {                                                                                             \
    EXPECT_EQ(prefix##_backward(nullptr, batch, sparse, dense, SPFFT_NO_SCALING),                  \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_backward(plan, batch, nullptr, dense, SPFFT_NO_SCALING),                    \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_backward(plan, batch, sparse, nullptr, SPFFT_NO_SCALING),                   \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_backward(plan, batch, sparse, dense, static_cast<SpfftScalingType>(7)),     \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_forward(nullptr, batch, dense, sparse, SPFFT_NO_SCALING),                   \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_forward(plan, batch, nullptr, sparse, SPFFT_NO_SCALING),                    \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_forward(plan, batch, dense, nullptr, SPFFT_NO_SCALING), SPFFT_INPUT_ERROR); \
    EXPECT_EQ(prefix##_forward(plan, batch, dense, sparse, static_cast<SpfftScalingType>(-1)),     \
              SPFFT_INPUT_ERROR);                                                                  \
    EXPECT_EQ(prefix##_backward(plan, 0, sparse, dense, SPFFT_NO_SCALING), SPFFT_INPUT_ERROR);     \
    EXPECT_EQ(prefix##_forward(plan, -1, dense, sparse, SPFFT_NO_SCALING), SPFFT_INPUT_ERROR);     \
    EXPECT_GT(std::strlen(spfft_last_error_message()), 0u);                                        \
    EXPECT_EQ(prefix##_backward(plan, batch, sparse, dense, SPFFT_FULL_SCALING), SPFFT_SUCCESS);   \
    EXPECT_EQ(prefix##_forward(plan, batch, dense, sparse, SPFFT_FULL_SCALING), SPFFT_SUCCESS);    \
    EXPECT_STREQ(spfft_last_error_message(), "");                                                  \
  } while (false)

TEST(CApi, AllPlanTypesQueriesAndArgumentValidation) {
  constexpr int32_t batch = 2, dx = 6, dy = 7, dz = 5;
#if defined(SPFFT_OMP) || defined(SPFFT_NATIVE_THREADS)
  constexpr int32_t kExpectedThreads = 2;
#else
  constexpr int32_t kExpectedThreads = 1;
#endif
  const std::vector<int32_t> idx = {0, 0, 0, 1, -2, 2, 3, 3, -1};
  constexpr int32_t n = 3;

  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_num_threads(opts, 2), SPFFT_SUCCESS);

  std::vector<double> sparse_d(2 * batch * n, 0.25), dense_d(2 * batch * dx * dy * dz);
  std::vector<float> sparse_f(2 * batch * n, 0.25f), dense_f(2 * batch * dx * dy * dz);

  {
    SpfftPlan3DSparseC2CFloat plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_float_create(&plan, dx, dy, dz, n, idx.data(), opts),
              SPFFT_SUCCESS);
    EXPECT_LOCAL_PLAN_QUERIES(spfft_plan_3d_sparse_c2c_float, plan, batch, dx, dy, dz, n);
    EXPECT_TRANSFORM_ARGUMENT_ERRORS(spfft_plan_3d_sparse_c2c_float, plan, batch, sparse_f.data(),
                                     dense_f.data());
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_backward(plan, batch, dense_f.data(), dense_f.data(),
                                                      SPFFT_NO_SCALING),
              SPFFT_INPUT_ERROR);  // aliasing
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_destroy(plan), SPFFT_SUCCESS);
  }
  {
    SpfftPlan3DSparseC2CDouble plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create(&plan, dx, dy, dz, n, idx.data(), opts),
              SPFFT_SUCCESS);
    EXPECT_LOCAL_PLAN_QUERIES(spfft_plan_3d_sparse_c2c_double, plan, batch, dx, dy, dz, n);
    EXPECT_TRANSFORM_ARGUMENT_ERRORS(spfft_plan_3d_sparse_c2c_double, plan, batch, sparse_d.data(),
                                     dense_d.data());
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(plan), SPFFT_SUCCESS);
  }

  // The constant test values are not a valid R2C spectrum (the Nyquist element lacks its
  // conjugate), so only check argument validation here, not results.
  const std::vector<int32_t> r2c_idx = {0, 0, 0, 1, -2, 2, 3, 3, -1};
  {
    SpfftPlan3DSparseR2CFloat plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_float_create(&plan, dx, dy, dz, n, r2c_idx.data(), opts),
              SPFFT_SUCCESS);
    EXPECT_LOCAL_PLAN_QUERIES(spfft_plan_3d_sparse_r2c_float, plan, batch, dx, dy, dz, n);
    EXPECT_TRANSFORM_ARGUMENT_ERRORS(spfft_plan_3d_sparse_r2c_float, plan, batch, sparse_f.data(),
                                     dense_f.data());
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(plan), SPFFT_SUCCESS);
  }
  {
    SpfftPlan3DSparseR2CDouble plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_r2c_double_create(&plan, dx, dy, dz, n, r2c_idx.data(), opts),
              SPFFT_SUCCESS);
    EXPECT_LOCAL_PLAN_QUERIES(spfft_plan_3d_sparse_r2c_double, plan, batch, dx, dy, dz, n);
    EXPECT_TRANSFORM_ARGUMENT_ERRORS(spfft_plan_3d_sparse_r2c_double, plan, batch, sparse_d.data(),
                                     dense_d.data());
    EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(plan), SPFFT_SUCCESS);
  }

  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

#undef EXPECT_LOCAL_PLAN_QUERIES
#undef EXPECT_TRANSFORM_ARGUMENT_ERRORS

TEST(CApi, PlanCreateArgumentValidation) {
  const std::vector<int32_t> idx = {0, 0, 0, 1, 1, 1};

  // NULL output handle pointer
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_create(nullptr, 4, 4, 4, 2, idx.data(), nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_create(nullptr, 4, 4, 4, 2, idx.data(), nullptr),
            SPFFT_INPUT_ERROR);

  // Negative element count, or NULL indices with a positive count
  SpfftPlan3DSparseC2CDouble c2c = reinterpret_cast<SpfftPlan3DSparseC2CDouble>(0x1);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_create(&c2c, 4, 4, 4, -1, idx.data(), nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(c2c, nullptr);
  c2c = reinterpret_cast<SpfftPlan3DSparseC2CDouble>(0x1);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_create(&c2c, 4, 4, 4, 2, nullptr, nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(c2c, nullptr);

  // Invalid indices are reported through the C interface.
  SpfftPlan3DSparseR2CDouble r2c = reinterpret_cast<SpfftPlan3DSparseR2CDouble>(0x1);
  const std::vector<int32_t> neg_x = {-1, 0, 0};
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_create(&r2c, 4, 4, 4, 1, neg_x.data(), nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(r2c, nullptr);
  EXPECT_NE(std::string(spfft_last_error_message()).find("R2C"), std::string::npos);
  const std::vector<int32_t> dup = {1, 1, 1, 1, 1, 1};
  SpfftPlan3DSparseC2CFloat c2c_f = reinterpret_cast<SpfftPlan3DSparseC2CFloat>(0x1);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_create(&c2c_f, 4, 4, 4, 2, dup.data(), nullptr),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(c2c_f, nullptr);

  // NULL indices are allowed for an empty plan, which zero-fills its dense output.
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create(&c2c, 4, 4, 4, 0, nullptr, nullptr),
            SPFFT_SUCCESS);
  std::vector<double> dense(2 * 64, 3.0);
  EXPECT_EQ(
      spfft_plan_3d_sparse_c2c_double_backward(c2c, 1, nullptr, dense.data(), SPFFT_NO_SCALING),
      SPFFT_SUCCESS);
  for (double v : dense) {
    EXPECT_EQ(v, 0.0);
  }
  EXPECT_EQ(
      spfft_plan_3d_sparse_c2c_double_forward(c2c, 1, dense.data(), nullptr, SPFFT_NO_SCALING),
      SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(c2c), SPFFT_SUCCESS);

#ifndef SPFFT_GPU
  SpfftOptions gpu_opts = nullptr;
  ASSERT_EQ(spfft_options_create(&gpu_opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(gpu_opts, SPFFT_PU_GPU), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_create(&c2c, 4, 4, 4, 2, idx.data(), gpu_opts),
            SPFFT_NOT_IMPLEMENTED_ERROR);
  EXPECT_EQ(c2c, nullptr);
  EXPECT_EQ(spfft_options_destroy(gpu_opts), SPFFT_SUCCESS);
#endif
}

TEST(CApi, OptionsArgumentValidation) {
  SpfftOptions opts = nullptr;
  EXPECT_EQ(spfft_options_create(nullptr), SPFFT_INPUT_ERROR);
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);

  int32_t nt = 0;
  int has_value = 0;
  SpfftProcessingUnit pu = SPFFT_PU_AUTO;
  SpfftAllocator alloc{};
  EXPECT_EQ(spfft_options_set_processing_unit(nullptr, SPFFT_PU_HOST), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_processing_unit(nullptr, &pu), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_processing_unit(opts, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_set_num_threads(nullptr, 2), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_clear_num_threads(nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_num_threads(nullptr, &nt, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_num_threads(opts, nullptr, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_num_threads(opts, &nt, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_set_allocator(nullptr, &alloc), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_allocator(nullptr, &alloc, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_allocator(opts, nullptr, &has_value), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_allocator(opts, &alloc, nullptr), SPFFT_INPUT_ERROR);

  // An invalid processing unit is rejected and leaves the previous value.
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_set_processing_unit(opts, static_cast<SpfftProcessingUnit>(42)),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_options_processing_unit(opts, &pu), SPFFT_SUCCESS);
  EXPECT_EQ(pu, SPFFT_PU_HOST);

  // No allocator by default; setting NULL resets a custom one.
  EXPECT_EQ(spfft_options_allocator(opts, &alloc, &has_value), SPFFT_SUCCESS);
  EXPECT_EQ(has_value, 0);
  CAllocState state;
  SpfftAllocator c_alloc{c_alloc_cb, c_dealloc_cb, &state};
  ASSERT_EQ(spfft_options_set_allocator(opts, &c_alloc), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_allocator(opts, &alloc, &has_value), SPFFT_SUCCESS);
  EXPECT_EQ(has_value, 1);
  EXPECT_EQ(alloc.allocate, c_alloc.allocate);
  EXPECT_EQ(alloc.deallocate, c_alloc.deallocate);
  ASSERT_EQ(spfft_options_set_allocator(opts, nullptr), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_allocator(opts, &alloc, &has_value), SPFFT_SUCCESS);
  EXPECT_EQ(has_value, 0);

  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

struct FailingAllocState {
  bool fail = false;
  CAllocState counts;
};

void* failing_alloc_cb(size_t size, size_t alignment, SpfftMemoryType memory_type, void* gpu_stream,
                       void* user_data) {
  auto* st = static_cast<FailingAllocState*>(user_data);
  if (st->fail) {
    return nullptr;
  }
  return c_alloc_cb(size, alignment, memory_type, gpu_stream, &st->counts);
}

void failing_dealloc_cb(void* ptr, size_t size, size_t alignment, SpfftMemoryType memory_type,
                        void* gpu_stream, void* user_data) {
  auto* st = static_cast<FailingAllocState*>(user_data);
  c_dealloc_cb(ptr, size, alignment, memory_type, gpu_stream, &st->counts);
}

TEST(CApi, AllocatorFailureAndOptionsLifetime) {
  FailingAllocState state;
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  SpfftAllocator c_alloc{failing_alloc_cb, failing_dealloc_cb, &state};
  ASSERT_EQ(spfft_options_set_allocator(opts, &c_alloc), SPFFT_SUCCESS);

  const int dx = 8, dy = 9, dz = 10;
  auto [idx, vals] =
      test_util::make_r2c_sphere_problem<double>(dx, dy, dz, 0.7, true, true, false, true);
  SpfftPlan3DSparseR2CDouble plan = nullptr;
  ASSERT_EQ(spfft_plan_3d_sparse_r2c_double_create(
                &plan, dx, dy, dz, static_cast<int32_t>(vals.size()), idx.data(), opts),
            SPFFT_SUCCESS);
  // The plan keeps its own copy of the options.
  ASSERT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);

  std::vector<double> dense(static_cast<size_t>(dx) * dy * dz);
  std::vector<std::complex<double>> back(vals.size());
  const auto* in = reinterpret_cast<const double*>(vals.data());
  auto* out = reinterpret_cast<double*>(back.data());

  state.fail = true;
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_backward(plan, 1, in, dense.data(), SPFFT_NO_SCALING),
            SPFFT_MEMORY_ALLOC_ERROR);
  EXPECT_GT(std::strlen(spfft_last_error_message()), 0u);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_forward(plan, 1, dense.data(), out, SPFFT_NO_SCALING),
            SPFFT_MEMORY_ALLOC_ERROR);

  // The plan stays usable after a failed allocation.
  state.fail = false;
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_backward(plan, 1, in, dense.data(), SPFFT_NO_SCALING),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_forward(plan, 1, dense.data(), out, SPFFT_FULL_SCALING),
            SPFFT_SUCCESS);
  EXPECT_LT(test_util::rel_l2_error_complex(back.data(), vals.data(), vals.size()), 1e-12);
  EXPECT_GT(state.counts.allocs, 0);
  EXPECT_EQ(state.counts.allocs, state.counts.deallocs);

  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(plan), SPFFT_SUCCESS);
}

TEST(CApi, LastErrorMessageIsThreadLocal) {
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");

  std::string thread_message;
  std::thread worker([&] {
    EXPECT_EQ(spfft_options_set_num_threads(opts, -1), SPFFT_INPUT_ERROR);
    thread_message = spfft_last_error_message();
  });
  worker.join();
  EXPECT_FALSE(thread_message.empty());
  EXPECT_STREQ(spfft_last_error_message(), "");

  // The message stays until the next call on this thread.
  EXPECT_EQ(spfft_options_set_num_threads(opts, 0), SPFFT_INPUT_ERROR);
  const std::string message = spfft_last_error_message();
  EXPECT_FALSE(message.empty());
  EXPECT_EQ(spfft_last_error_message(), message);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
  EXPECT_STREQ(spfft_last_error_message(), "");
}

}  // namespace

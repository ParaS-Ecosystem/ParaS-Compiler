# LAMMPS (KOKKOS package, SYCL backend) with ParaS

LAMMPS runs on SYCL through its KOKKOS package with Kokkos' SYCL backend
(Kokkos 5.2.1, bundled in LAMMPS stable_30Sep2026_update1). Kokkos is
written for DPC++, so it is compiled through `parascc-kokkos`, which drops
the DPC++-only options and adds what the ParaS backend needs.

## Build (CPU backend, serial, no MPI)

```bash
export PATH=<paras-prefix>/bin:$PATH
git clone -b stable --depth 1 https://github.com/lammps/lammps.git
mkdir build-paras && cd build-paras
cmake ../lammps/cmake \
  -DCMAKE_CXX_COMPILER=<paras-src>/examples/lammps/parascc-kokkos \
  -DCMAKE_BUILD_TYPE=Release \
  -DPKG_KOKKOS=on -DKokkos_ENABLE_SYCL=on -DKokkos_ENABLE_SERIAL=on \
  -DKokkos_ENABLE_ONEDPL=OFF -DBUILD_MPI=off -DBUILD_OMP=off \
  -DPKG_MOLECULE=on -DPKG_KSPACE=off
make -j8 lmp
```

For a GPU, set the device before cmake (and keep it set for `make`):
`export PARAS_KK_DEVICE=cuda:sm_70` or `hip:gfx942`.

## Run

```bash
cp ../lammps/bench/in.lj . && sed -i 's/^run.*/run 100/' in.lj
./lmp -k on g 1 -sf kk -in in.lj
```

Kokkos counts the SYCL device as a GPU, so use `-k on g 1` (`t 1` stops with
"GPU-enabled backend but no GPUs are requested") even on the CPU backend.

Step 100 must match `bench/log.15Jul25.lj.fixed.g++.1`:

```
   Step          Temp          E_pair         E_mol          TotEng         Press
         0   1.44          -6.7733681      0             -4.6134356     -5.0197073
       100   0.7574531     -5.7585055      0             -4.6223613      0.20726105
```


# Third-party notices

diive is licensed under the GNU General Public License v3.0 (see [LICENSE](LICENSE)).

Some diive modules contain code that was ported (translated to Python and changed) from the projects below. Their licenses require that diive keeps their copyright notices and license texts. This file contains them. Each ported module also names its source in a comment below the module docstring.

| Project | Copyright | License | diive modules |
|---|---|---|---|
| [ONEFlux](https://github.com/fluxnet/ONEFlux) 1.3.7 | The Regents of the University of California, through Lawrence Berkeley National Laboratory | BSD-3-Clause-LBNL | `flux/lowres/uncertainty.py`, `ustar_cp_detection.py`, `_ustar_cp_core.py`, `_ustar_cp_numerics.py`, `ustar_mp_detection.py`, `_ustar_mp_kernels.py`, `ustar_reference.py`, `flux/partitioning/daytime_oneflux.py`, `nighttime_oneflux.py`, `gapfilling/longgaps.py`, `mds.py`, `similarity.py`, `variables/radiation.py` |
| [REddyProc](https://github.com/EarthyScience/REddyProc) 1.3.4 | Department for Biogeochemical Integration at MPI-BGC, Jena, Germany | GPL (>= 2) | `flux/lowres/ustar_reddyproc_detection.py`, `_ustar_rp_kernels.py`, `_ustar_rp_numerics.py`, `flux/partitioning/daytime_reddyproc.py`, `nighttime_reddyproc.py`, `gapfilling/similarity.py` |
| [mlegp](https://cran.r-project.org/package=mlegp) | Garrett M. Dancik | GPL (>= 2) | `flux/partitioning/daytime_reddyproc.py` |
| [R](https://www.r-project.org/) (`nls`, LINPACK `dqrdc2`, `optim`, `optimHess`) | The R Core Team | GPL (>= 2) | `flux/partitioning/daytime_reddyproc.py`, `nighttime_reddyproc.py` |
| [bigleaf](https://cran.r-project.org/package=bigleaf) | Juergen Knauer, Thomas Wutzler and contributors | GPL (>= 2) | `variables/thermodynamic.py` |
| SFMT 1.3 (SIMD-oriented Fast Mersenne Twister, part of mlegp) | Mutsuo Saito, Makoto Matsumoto and Hiroshima University | BSD-3-Clause | `flux/partitioning/daytime_reddyproc.py` |
| liblbfgs 1.x (part of mlegp) | Jorge Nocedal, Naoaki Okazaki | MIT | `flux/partitioning/daytime_reddyproc.py` |
| Microsoft Universal C Runtime (`qsort`) | Microsoft Corporation | MIT | `flux/lowres/_ustar_mp_kernels.py` |
| [FFP](https://footprint.kljun.net/) v1.42 (Kljun et al. 2015) | Natascha Kljun | ISC-style (below) | `core/funcs/ffp_kernel.py`, `flux/lowres/footprint.py` |
| [scikit-learn](https://scikit-learn.org/) | The scikit-learn developers | BSD-3-Clause | `preprocessing/outlier_detection/lof.py` (three parameter descriptions, credited in the docstring) |

All paths are relative to the `diive/` package folder.

## GPL-licensed sources

REddyProc, mlegp, R and bigleaf are licensed under the GNU General Public License, version 2 or any later version. diive uses their code under version 3 of that license, which is the license of diive. The full text is in [LICENSE](LICENSE). diive changed this code: it was translated from R and C to Python.

## ONEFlux

```text
Copyright (c) 2014-2018, The Regents of the University of California,
through Lawrence Berkeley National Laboratory (subject to receipt
of any required approvals from the U.S. Dept. of Energy).
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
(1) Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer. (2) Redistributions
in binary form must reproduce the above copyright notice, this list of
conditions and the following disclaimer in the documentation and/or other
materials provided with the distribution. (3) Neither the name of the
University of California, Lawrence Berkeley National Laboratory, U.S.
Dept. of Energy nor the names of its contributors may be used to endorse or
promote products derived from this software without specific prior written
permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes, patches,
or upgrades to the features, functionality or performance of the source
code ("Enhancements") to anyone; however, if you choose to make your
Enhancements available either publicly, or directly to Lawrence Berkeley
National Laboratory, without imposing a separate written license agreement
for such Enhancements, then you hereby grant the following license:
a non-exclusive, royalty-free perpetual license to install, use, modify,
prepare derivative works, incorporate into other computer software,
distribute, and sublicense such enhancements or derivative works thereof,
in binary and source code form.
```

## FFP (Flux Footprint Prediction)

```text
Copyright (c) 2015 - 2025 Natascha Kljun

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

## SFMT

```text
Copyright (c) 2006,2007 Mutsuo Saito, Makoto Matsumoto and Hiroshima
University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of the Hiroshima University nor the names of
      its contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## liblbfgs

```text
Copyright (c) 1990, Jorge Nocedal
Copyright (c) 2007, Naoaki Okazaki
All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Microsoft Universal C Runtime

Microsoft released this part of the UCRT source under the MIT license, in the NuGet package [Microsoft.Windows.SDK.CRTSource](https://www.nuget.org/packages/Microsoft.Windows.SDK.CRTSource).

```text
Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

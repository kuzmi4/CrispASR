# Build the Windows x64 MSVC Vulkan DLL SDK for Recheo.
# Mirrors context-assist/build-static.sh for macOS; the flags reproduce the
# ca-0.8.61.5-local crispasr-windows-x64-msvc-vulkan.zip (with RNNoise now).
#
# Usage: .\context-assist\build-windows-sdk.ps1 [-OutDir ..\dist] [-BuildDir ..\build-win-release]
# Requires: VS Build Tools (x64 C++), Ninja, CMake, Vulkan SDK, git.
param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\dist'),
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\build-win-release')
)
$ErrorActionPreference = 'Stop'
$src = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $src

# Import the Visual Studio x64 developer environment (vcvars64.bat).
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'vswhere.exe not found; install Visual Studio Build Tools' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'Visual Studio C++ x64 build tools not found' }
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}

# Locate the Vulkan SDK (headers + glslc).
if (-not $env:VULKAN_SDK) {
    $sdk = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if (-not $sdk) { throw 'VULKAN_SDK is not set and C:\VulkanSDK has no SDK' }
    $env:VULKAN_SDK = $sdk.FullName
}
$env:Path = "$(Join-Path $env:VULKAN_SDK 'Bin');$env:Path"

Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
& cmake -S $src -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DBUILD_SHARED_LIBS=ON `
    -DGGML_BACKEND_DL=ON `
    -DGGML_VULKAN=ON `
    -DGGML_CUDA=OFF `
    -DGGML_NATIVE=OFF `
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON `
    -DGGML_OPENMP=OFF `
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON `
    -DGGML_CCACHE=OFF `
    -DCRISPASR_BUILD_TESTS=OFF `
    -DCRISPASR_BUILD_EXAMPLES=OFF `
    -DCRISPASR_BUILD_SERVER=OFF `
    -DCRISPASR_OPUS=OFF `
    -DCRISPASR_AMR=OFF `
    -DCRISPASR_NO_C2PA_NATIVE=ON `
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

& cmake --build $BuildDir --target crispasr-lib --parallel
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }

$dll = Join-Path $BuildDir 'bin\crispasr.dll'
$exports = & dumpbin /nologo /exports $dll
if (-not ($exports -match 'crispasr_enhance_rnnoise_stream_new') -or
    -not ($exports -match 'rnnoise_process_frame')) {
    throw 'RNNoise symbols missing from crispasr.dll'
}

$out = (New-Item -ItemType Directory -Force -Path $OutDir).FullName
$stage = Join-Path $out 'crispasr-windows-x64-msvc-vulkan'
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$stage\bin", "$stage\include", "$stage\lib" | Out-Null
Copy-Item "$BuildDir\bin\crispasr.dll", "$BuildDir\bin\ggml*.dll" "$stage\bin\"
Copy-Item "$BuildDir\src\crispasr.lib", "$BuildDir\ggml\src\ggml.lib", "$BuildDir\ggml\src\ggml-base.lib" "$stage\lib\"
Copy-Item 'include\crispasr.h', 'include\crispasr_session.h' "$stage\include\"
Copy-Item 'ggml\include\ggml.h', 'ggml\include\ggml-alloc.h', 'ggml\include\ggml-backend.h', 'ggml\include\ggml-cpu.h' "$stage\include\"
# Recheo pins header SHA-256 values computed on LF checkouts; normalize
# Windows CRLF copies so the hashes stay identical across platforms.
Get-ChildItem "$stage\include\*.h" | ForEach-Object {
    $text = [IO.File]::ReadAllText($_.FullName) -replace "`r`n", "`n"
    [IO.File]::WriteAllText($_.FullName, $text, [Text.UTF8Encoding]::new($false))
}
Copy-Item 'LICENSE', 'THIRD_PARTY_NOTICES.txt' "$stage\"
Copy-Item 'ggml\LICENSE' "$stage\LICENSE.ggml"

$rev = (git rev-parse HEAD).Trim()
$ggmlRev = (git -C ggml rev-parse HEAD).Trim()
@"
revision=$rev
ggml=$ggmlRev
compiler=MSVC $env:VCToolsVersion
x64 /MD AVX2 FMA F16C BMI2
backend=vulkan (dynamic plugins in bin/)
link=dylib=crispasr dylib=ggml-base
-DCMAKE_BUILD_TYPE=Release
-DBUILD_SHARED_LIBS=ON
-DGGML_BACKEND_DL=ON
-DGGML_VULKAN=ON
-DGGML_CUDA=OFF
-DGGML_NATIVE=OFF
-DGGML_AVX2=ON
-DGGML_FMA=ON
-DGGML_F16C=ON
-DGGML_BMI2=ON
-DGGML_OPENMP=OFF
-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
-DGGML_CCACHE=OFF
-DCRISPASR_BUILD_TESTS=OFF
-DCRISPASR_BUILD_EXAMPLES=OFF
-DCRISPASR_BUILD_SERVER=OFF
-DCRISPASR_OPUS=OFF
-DCRISPASR_AMR=OFF
-DCRISPASR_NO_C2PA_NATIVE=ON
-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL
"@ | Set-Content -Path "$stage\BUILD-INFO" -Encoding ascii

$zip = Join-Path $out 'crispasr-windows-x64-msvc-vulkan.zip'
Remove-Item $zip, "${zip}.sha256" -ErrorAction SilentlyContinue
Get-ChildItem $stage -Recurse | ForEach-Object { $_.LastWriteTime = [datetime]'2000-01-01T00:00:00Z' }
Compress-Archive -Path "$stage\*" -DestinationPath $zip -Force
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
"$hash  crispasr-windows-x64-msvc-vulkan.zip" | Set-Content -Encoding ascii "${zip}.sha256"

Write-Output "crispasr $rev (ggml $ggmlRev) -> $zip"
Get-Content "${zip}.sha256"

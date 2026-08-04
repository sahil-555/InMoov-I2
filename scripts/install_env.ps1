# Build-pass-0 environment installer (native Windows, 6 GB-VRAM-aware).
# Creates .venv on native Python 3.12, installs CUDA 12.1 torch + the pinned stack.
# Logs everything to install.log. Extras are non-fatal.
$ErrorActionPreference = 'Continue'
Set-Location 'E:\Projects\inMoovi2'
$py  = 'C:\Users\Eksdee Sama\AppData\Local\Programs\Python\Python312\python.exe'
$log = 'E:\Projects\inMoovi2\install.log'
"=== install start $(Get-Date -Format o) ===" | Out-File -FilePath $log -Encoding utf8

& $py -m venv .venv  *>> $log
$vpy = 'E:\Projects\inMoovi2\.venv\Scripts\python.exe'

& $vpy -m pip install -U pip wheel setuptools  *>> $log
"=== torch cu121 ===" | Out-File -FilePath $log -Append -Encoding utf8
& $vpy -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.1 torchvision==0.19.1  *>> $log
"=== pypi requirements ===" | Out-File -FilePath $log -Append -Encoding utf8
& $vpy -m pip install -r requirements.txt  *>> $log
"=== extras (non-fatal) ===" | Out-File -FilePath $log -Append -Encoding utf8
try { & $vpy -m pip install -r requirements-extras.txt  *>> $log } catch { "extras failed: $($_.Exception.Message)" | Out-File -FilePath $log -Append -Encoding utf8 }

"=== import check ===" | Out-File -FilePath $log -Append -Encoding utf8
& $vpy -c "import torch,mujoco,cv2,open3d,ultralytics,serial,trimesh,yaml,numpy,scipy; print('CORE_IMPORTS_OK torch',torch.__version__,'cuda',torch.cuda.is_available())"  *>> $log
"=== install done $(Get-Date -Format o) ===" | Out-File -FilePath $log -Append -Encoding utf8
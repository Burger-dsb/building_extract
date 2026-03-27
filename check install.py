import importlib
import pkg_resources
import sys

# 需要检查的包及其最低版本
required_packages = {
    'torch': '2.0.0',
    'torchvision': '0.15.0',
    'opencv-python': '4.8.0',
    'tqdm': '4.66.0',
    'peft': '0.6.2',
    'bitsandbytes': '0.41.1',
    'accelerate': '0.24.1',
    'segment_anything': '1.0.0',  # 注意：包名是下划线
    'einops': '0.7.0',
    'PIL': '10.0.0'  # Pillow的导入名
}

# 包名映射（导入名 vs pip包名）
import_names = {
    'opencv-python': 'cv2',
    'PIL': 'PIL',
    'segment_anything': 'segment_anything'
}

print("=" * 60)
print("检查包安装状态")
print("=" * 60)

all_installed = True
installed_packages = []

for package, min_version in required_packages.items():
    try:
        # 确定导入名
        import_name = import_names.get(package, package)

        # 尝试导入
        if import_name == 'PIL':
            # PIL特殊处理
            module = importlib.import_module('PIL')
            version = module.__version__
        elif import_name == 'segment_anything':
            # segment-anything特殊处理
            module = importlib.import_module('segment_anything')
            version = getattr(module, '__version__', '未知版本')
        else:
            module = importlib.import_module(import_name)
            version = getattr(module, '__version__', '未知版本')

        # 对于torchvision，需要特殊处理版本获取
        if import_name == 'torchvision':
            version = module.__version__

        # 检查版本
        try:
            if version != '未知版本':
                from pkg_resources import parse_version

                if parse_version(version) >= parse_version(min_version):
                    status = "✓ 满足"
                else:
                    status = f"✗ 版本过低 ({version} < {min_version})"
                    all_installed = False
            else:
                status = "✓ 已安装 (版本未知)"
        except:
            status = "✓ 已安装 (版本检查跳过)"

        installed_packages.append((package, version, status))
        print(f"{package:<20} {version:<15} {status}")

    except ImportError as e:
        all_installed = False
        installed_packages.append((package, "未安装", "✗ 未安装"))
        print(f"{package:<20} {'未安装':<15} ✗ 未安装")

print("=" * 60)

# 额外检查
print("\n额外检查：")
try:
    import torch

    print(f"PyTorch CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
except:
    print("PyTorch CUDA检查失败")

print("=" * 60)

if all_installed:
    print("\n✅ 所有包都成功安装！")
else:
    print("\n❌ 有些包未安装或版本不满足要求")
    print("请运行: pip install -r requirements.txt")
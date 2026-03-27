import torch
import torchvision
import torchaudio
import sys


def test_installation():
    print("=" * 50)
    print("PyTorch环境测试")
    print("=" * 50)

    # 测试1: 版本检查
    print("\n[测试1] 包版本检查:")
    print(f"Python版本: {sys.version}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"Torchvision版本: {torchvision.__version__}")
    print(f"Torchaudio版本: {torchaudio.__version__}")

    # 测试2: CUDA可用性
    print("\n[测试2] CUDA可用性检查:")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA是否可用: {cuda_available}")

    if cuda_available:
        print(f"PyTorch使用的CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            print(f"\nGPU {i}:")
            print(f"  名称: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"  总内存: {props.total_memory / 1024 ** 3:.2f} GB")
            print(f"  计算能力: {props.major}.{props.minor}")
    else:
        print("警告: CUDA不可用，将无法使用GPU加速")

    # 测试3: 简单计算测试
    print("\n[测试3] 简单计算测试:")
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    c = a + b
    print(f"CPU计算: {a} + {b} = {c}")

    if cuda_available:
        a_gpu = a.cuda()
        b_gpu = b.cuda()
        c_gpu = a_gpu + b_gpu
        print(f"GPU计算: 结果 {c_gpu.cpu()} (已移回CPU)")

    # 测试4: 随机数生成
    print("\n[测试4] 随机数生成测试:")
    random_tensor = torch.randn(3, 3)
    print(f"随机矩阵:\n{random_tensor}")
    print(f"矩阵形状: {random_tensor.shape}")

    print("\n" + "=" * 50)
    print("测试完成！")
    if cuda_available:
        print("✅ 环境配置成功，CUDA可用！")
    else:
        print("⚠️  PyTorch安装成功，但CUDA不可用")
    print("=" * 50)


if __name__ == "__main__":
    test_installation()
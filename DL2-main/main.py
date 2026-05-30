import subprocess
import os

print("=" * 60)
print("🏃‍♂️ OLYMPIC SPORTS RECOGNITION SYSTEM")
print("=" * 60)

# Chọn mode
print("\nChọn chế độ:")
print("1. Train CNN model")
print("2. Train CNN-LSTM model")
print("3. Train cả 2 và so sánh")
print("4. Predict với model đã train")

choice = input("\nNhập lựa chọn (1-4): ")

if choice == "1":
    print("\n🚀 Training CNN...")
    subprocess.run(["python", "training/train_cnn.py"])
    
elif choice == "2":
    print("\n🚀 Training CNN-LSTM...")
    subprocess.run(["python", "training/train_cnn_lstm.py"])
    
elif choice == "3":
    print("\n🚀 Training CNN...")
    subprocess.run(["python", "training/train_cnn.py"])
    print("\n🚀 Training CNN-LSTM...")
    subprocess.run(["python", "training/train_cnn_lstm.py"])
    print("\n✅ Đã train xong cả 2 model!")
    print("- CNN model: cnn_model.h5")
    print("- CNN-LSTM model: cnn_lstm_model.h5")
    
elif choice == "4":
    video_path = input("Nhập đường dẫn đến video cần predict: ")
    print("\n🔮 Predicting...")
    subprocess.run(["python", "predict.py", video_path])
from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")  #to load yolo nano

    #Train the model
    results = model.train(
        
        data="/Users/ananya/Downloads/archive/data.yaml", 
        
        epochs=50,
        imgsz=640,
        device="mps",  # Apple Silicon GPU acceleration
        workers=2
    )

if __name__ == "__main__":
    main()
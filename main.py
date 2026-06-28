"""
============================================================
  GROUNDNUT DISEASE DETECTION – MAIN PIPELINE RUNNER
============================================================
  python main.py --step all          # full pipeline
  python main.py --step data         # preprocessing only
  python main.py --step train        # training only
  python main.py --step evaluate     # evaluation only
  python main.py --step predict --path data/test/leaf.jpg
  python main.py --step webcam       # live webcam
"""
import argparse, os

def main():
    parser = argparse.ArgumentParser(description="Groundnut Disease Detection Pipeline")
    parser.add_argument("--step", choices=["all","data","train","evaluate","predict","webcam"], default="all")
    parser.add_argument("--path",   type=str, default="")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    os.makedirs("outputs", exist_ok=True)

    if args.step in ("all", "data"):
        print("\n" + "="*55 + "\n  STEP 1 – DATA PREPROCESSING\n" + "="*55)
        from src.data_preprocessing import build_generators, plot_class_distribution, visualise_samples
        train_gen, val_gen, class_names = build_generators()
        plot_class_distribution()
        visualise_samples(train_gen, class_names)

    if args.step in ("all", "train"):
        print("\n" + "="*55 + "\n  STEP 2 – MODEL TRAINING\n" + "="*55)
        from src.train import train, plot_history
        history = train()
        plot_history(history)

    if args.step in ("all", "evaluate"):
        print("\n" + "="*55 + "\n  STEP 3 – EVALUATION\n" + "="*55)
        from src.evaluate import evaluate
        evaluate()

    if args.step == "predict":
        if not args.path:
            print("❌  Provide --path to an image file."); return
        from src.predict import predict_image, load_model_and_classes
        model, class_names = load_model_and_classes()
        predict_image(args.path, model=model, class_names=class_names)

    if args.step == "webcam":
        from src.predict import realtime_webcam, load_model_and_classes
        model, class_names = load_model_and_classes()
        realtime_webcam(camera_index=args.camera, model=model, class_names=class_names)

    if args.step == "all":
        print("\n✅  Full pipeline complete! Check the outputs/ folder.")

if __name__ == "__main__":
    main()

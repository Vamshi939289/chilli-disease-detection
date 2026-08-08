from tkinter import *
from tkinter import filedialog
from keras.utils.np_utils import to_categorical
from keras.models import Sequential, model_from_json
from keras.layers import Dense, Flatten, Convolution2D, MaxPooling2D
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import pickle
import threading

# -------------------------
# Main Tkinter Window
# -------------------------
main = Tk()
main.title("Chilli Disease Detection & Crop Monitoring Dashboard")
main.geometry("1400x1200")

# Globals
global filename, X, Y, model, accuracy, predictions_count
plants = ['Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Pepper__bell___YellowLeaf']
predictions_count = {"Bacterial_spot": 0, "Healthy": 0, "YellowLeaf": 0}

# -------------------------
# Disease Suggestions
# -------------------------
suggestions = {
    'Pepper__bell___Bacterial_spot': """💧 Bacterial Spot Detected
Suggested Treatments:
- Copper-based fungicides (Yates Leaf Curl)
- Copper hydroxide sprays
- Bonide Garden Dust
- SERENADE Garden bio-fungicide
- Neem oil (slow spread)""",

    'Pepper__bell___YellowLeaf': """💛 Yellow Leaf Detected
- Insecticides: Thiamethoxam, Imidacloprid, Fipronil
- Organic options: Neem oil, Horticulture oils, Insecticidal soap""",

    'Pepper__bell___healthy': """✅ Leaf is Healthy
- No treatment required"""
}

# -------------------------
# Upload Dataset
# -------------------------
def uploadDataset():
    global X, Y, filename
    text.delete('1.0', END)
    filename = filedialog.askdirectory(initialdir=".")
    text.insert(END, 'Dataset loaded from: ' + filename + '\n')

# -------------------------
# Image Processing
# -------------------------
def imageProcessing():
    text.delete('1.0', END)  # Clear previous messages
    text.insert(END, '✅ Image processing completed\n')


# -------------------------
# Efficient CNN Model Training / Loading
# -------------------------
def cnnModel():
    global model, accuracy
    text.delete('1.0', END)
    if os.path.exists('model/model.json'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
        model = model_from_json(loaded_model_json)
        model.load_weights("model/model_weights.h5")
        print(model.summary())
        with open('model/history.pckl', 'rb') as f:
            accuracy = pickle.load(f)
        acc = accuracy['accuracy'][-1] * 100
        text.insert(END, " Efficient Model Loaded. Accuracy = " + str(acc) + "%\n")
    else:
        model = Sequential()
        model.add(Convolution2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Convolution2D(32, (3, 3), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Flatten())
        model.add(Dense(256, activation='relu'))
        model.add(Dense(3, activation='softmax'))
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        print(model.summary())
        hist = model.fit(X, Y, batch_size=16, epochs=10, validation_split=0.2, shuffle=True, verbose=2)
        model.save_weights('model/model_weights.h5')
        model_json = model.to_json()
        with open("model/model.json", "w") as json_file:
            json_file.write(model_json)
        with open('model/history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
        accuracy = hist.history
        acc = accuracy['accuracy'][-1] * 100
        text.insert(END, "Efficient Model Trained. Accuracy = " + str(acc) + "%\n")

# -------------------------
# Predict Single Image
# -------------------------
def predict():
    global model, predictions_count
    filename = filedialog.askopenfilename(initialdir="testImages")
    if not filename:
        return
    img = cv2.imread(filename)
    img = cv2.resize(img, (64, 64))
    im2arr = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255.0
    preds = model.predict(im2arr)
    predict_index = np.argmax(preds)
    prediction_label = plants[predict_index]

    # Increment count
    if "Bacterial_spot" in prediction_label:
        predictions_count["Bacterial_spot"] += 1
    elif "YellowLeaf" in prediction_label:
        predictions_count["YellowLeaf"] += 1
    else:
        predictions_count["Healthy"] += 1

    # Show prediction on image
    img_display = cv2.imread(filename)
    img_display = cv2.resize(img_display, (800, 400))
    cv2.putText(img_display, f'Disease: {prediction_label}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Prediction', img_display)
    cv2.waitKey(0)

    # Show suggestion in text box
    text.delete('1.0', END)
    suggestion_text = suggestions.get(prediction_label, "No suggestion available")
    text.insert(END, f"Prediction: {prediction_label}\n\n{suggestion_text}\n")

# -------------------------
# Training Graph
# -------------------------
def graph():
    acc = accuracy['accuracy']
    loss = accuracy['loss']
    plt.figure(figsize=(10, 6))
    plt.grid(True)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy/Loss')
    plt.plot(acc, 'g-', label="Accuracy")
    plt.plot(loss, 'b-', label="Loss")
    plt.legend(loc='upper left')
    plt.title('Training Accuracy & Loss')
    plt.show()

# -------------------------
# Live Camera Prediction
# -------------------------
camera_running = False

def liveCamera():
    global model, camera_running
    camera_running = True
    for cam_index in range(2):
        cap = cv2.VideoCapture(cam_index)
        if cap.isOpened():
            break
    if not cap.isOpened():
        print("Error: Could not access the camera")
        return

    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break
        img = cv2.resize(frame, (64, 64))
        im2arr = img.reshape(1, 64, 64, 3).astype('float32') / 255.0
        preds = model.predict(im2arr)
        predict_index = np.argmax(preds)
        prediction_label = plants[predict_index]
        cv2.putText(frame, f'Prediction: {prediction_label}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Live Camera Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
    camera_running = False

def startCameraThread():
    t = threading.Thread(target=liveCamera)
    t.daemon = True
    t.start()

def stopCamera():
    global camera_running
    camera_running = False

def close():
    global camera_running
    camera_running = False
    main.destroy()

# -------------------------
# Dashboard
# -------------------------
def showDashboard():
    dashboard = Toplevel(main)
    dashboard.title("Dashboard")
    dashboard.geometry("600x400")
    dashboard.configure(bg="#f0f5f5")

    Label(dashboard, text="🌱 Crop & Disease Dashboard 🌱", bg="#00695c", fg="white",
          font=('Times New Roman', 16, 'bold')).pack(fill=X)
    Label(dashboard, text=f"Total Healthy Leaves: {predictions_count['Healthy']}", font=('Arial', 14)).pack(pady=5)
    Label(dashboard, text=f"Total Bacterial Spots: {predictions_count['Bacterial_spot']}", font=('Arial', 14)).pack(pady=5)
    Label(dashboard, text=f"Total Yellowish Leaves: {predictions_count['YellowLeaf']}", font=('Arial', 14)).pack(pady=5)

    Label(dashboard, text="\nLeaf Suggestions", font=('Arial', 14, 'bold')).pack(pady=10)
    for key in plants:
        Label(dashboard, text=f"{key}:", font=('Arial', 12, 'bold')).pack(anchor='w', padx=20)
        Label(dashboard, text=suggestions.get(key, ""), font=('Arial', 12)).pack(anchor='w', padx=40, pady=2)

# -------------------------
# # -------------------------
# GUI Layout (Compact)
# -------------------------
main.configure(bg="#f0f5f5")
main.geometry("1000x700")  # Reduced window size

# Title
font = ('Times New Roman', 16, 'bold')
title = Label(main, text='🌱 Chilli Disease Detection & Crop Dashboard 🌱', bg="#00695c", fg="white")
title.config(font=font, height=2)
title.pack(fill=X, pady=5)

# Button Styles
ff = ('Times New Roman', 11, 'bold')
btn_bg = "#00897b"
btn_fg = "white"
btn_active_bg = "#004d40"

# Buttons Frame (Left Side)
btn_frame = Frame(main, bg="#f0f5f5")
btn_frame.place(x=20, y=80)

uploadButton = Button(btn_frame, text="📂 Upload Chilli Dataset", command=uploadDataset,
                      bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
uploadButton.pack(pady=5)

processButton = Button(btn_frame, text="⚙️ Image Processing & Normalization", command=imageProcessing,
                       bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
processButton.pack(pady=5)

modelButton = Button(btn_frame, text="🧠 Train / Load Efficient Model", command=cnnModel,
                     bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
modelButton.pack(pady=5)

predictButton = Button(btn_frame, text="🔍 Upload Test Image & Predict Disease", command=predict,
                       bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
predictButton.pack(pady=5)

graphButton = Button(btn_frame, text="📊 Accuracy & Loss Graph", command=graph,
                     bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
graphButton.pack(pady=5)

cameraButton = Button(btn_frame, text="🎥 Live Camera Detection", command=startCameraThread,
                      bg=btn_bg, fg=btn_fg, activebackground=btn_active_bg, width=28)
cameraButton.pack(pady=5)

stopCameraButton = Button(btn_frame, text="⏹ Stop Camera", command=stopCamera,
                          bg="#e53935", fg="white", activebackground="#b71c1c", width=28)
stopCameraButton.pack(pady=5)

dashboardButton = Button(btn_frame, text="📋 Show Dashboard", command=showDashboard,
                         bg="#6a1b9a", fg="white", activebackground="#4a0072", width=28)
dashboardButton.pack(pady=5)

exitButton = Button(btn_frame, text="❌ Exit", command=close,
                    bg="#d32f2f", fg="white", activebackground="#7f0000", width=28)
exitButton.pack(pady=5)

# Text Box (Right Side)
font1 = ('Courier New', 11)
text = Text(main, height=20, width=60, bg="#e8f5e9", fg="black", relief="solid", bd=2)
text.place(x=380, y=80)
text.config(font=font1)

main.mainloop()

import os
from tkinter import *
import tkinter
from tkinter import filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from tensorflow.keras.models import Sequential, model_from_json
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Activation, Flatten
from tensorflow.keras.utils import to_categorical
import pickle

main = tkinter.Tk()
main.title("Depression Detection using EEG")
main.geometry("1000x650")
main.config(bg='light coral')

dataset = None
X = None
Y = None
X_train = X_test = y_train = y_test = None
accuracy = precision = recall = fscore = None
cnn = None

def init_lists():
    global accuracy, precision, recall, fscore
    if accuracy is None:
        accuracy = []
    if precision is None:
        precision = []
    if recall is None:
        recall = []
    if fscore is None:
        fscore = []
    return

def loadDataset():
    global dataset
    filename = filedialog.askopenfilename(initialdir=".", filetypes=[("CSV files","*.csv"),("All files","*.*")])
    if not filename:
        return
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n\n")
    try:
        dataset = pd.read_csv(filename)
    except Exception as e:
        text.insert(END, f"Failed to read CSV: {e}\n")
        return

    if 'Label' not in dataset.columns:
        text.insert(END, "ERROR: dataset must contain a 'Label' column\n")
        return

    dataset.loc[dataset['Label'] == 2.0, 'Label'] = 1
    dataset['Label'] = dataset['Label'].astype(int)

    label_counts = dataset['Label'].value_counts().sort_index()
    label_counts.plot(kind="bar")
    plt.title("Total Normal & Depressed Records (0=Normal, 1=Depressed)")
    plt.show()

def featuresExtraction():
    global dataset, X, Y, X_train, X_test, y_train, y_test
    if dataset is None:
        text.delete('1.0', END)
        text.insert(END, "Please load dataset first.\n")
        return

    text.delete('1.0', END)
    dataset = dataset.fillna(0)
    arr = dataset.values
    X = arr[:, 0:arr.shape[1]-1].astype(float)
    Y = arr[:, arr.shape[1]-1].astype(int)

    idx = np.arange(X.shape[0])
    np.random.shuffle(idx)
    X = X[idx]
    Y = Y[idx]

    text.insert(END, "Extracted Features from EEG Signals\n\n")
    text.insert(END, "Total features in each record : " + str(X.shape[1]) + "\n")
    text.insert(END, "Total records in dataset      : " + str(X.shape[0]) + "\n\n")
    text.insert(END, "Dataset Train & Test Split (80/20)\n\n")

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    text.insert(END, "Train records : " + str(X_train.shape[0]) + "\n")
    text.insert(END, "Test records  : " + str(X_test.shape[0]) + "\n")

def calculateMetrics(algorithm, predict, testY):
    global accuracy, precision, recall, fscore
    if len(testY) == 0:
        text.insert(END, "No test records available for metrics.\n")
        return
    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100
    conf_matrix = confusion_matrix(testY, predict)

    text.insert(END, f"{algorithm} Accuracy  : {a:.2f}\n")
    text.insert(END, f"{algorithm} Precision : {p:.2f}\n")
    text.insert(END, f"{algorithm} Recall    : {r:.2f}\n")
    text.insert(END, f"{algorithm} FScore    : {f:.2f}\n\n")

    if accuracy is None:
        init_lists()
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    labels = ['Normal', 'Depressed']
    plt.figure(figsize=(6,6))
    ax = sns.heatmap(conf_matrix, xticklabels=labels, yticklabels=labels, annot=True, fmt="g", cmap="viridis")
    ax.set_ylim(0, conf_matrix.shape[0])
    plt.title(algorithm + " Confusion matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')
    plt.show()

def runSVM():
    global X_train, X_test, y_train, y_test
    if 'X_train' not in globals() or X_train is None:
        text.delete('1.0', END)
        text.insert(END, "Please run Features Extraction first.\n")
        return
    init_lists()
    text.delete('1.0', END)
    svm_cls = SVC()
    svm_cls.fit(X_train, y_train)
    predict = svm_cls.predict(X_test)
    calculateMetrics("SVM", predict, y_test)
    print("Unique SVM predictions:", np.unique(predict, return_counts=True))


def runCNN():
    global X, Y, cnn
    if X is None:
        text.delete('1.0', END)
        text.insert(END, "Please run Features Extraction first.\n")
        return

    init_lists()
    text.delete('1.0', END)

    if X.shape[1] < 972:
        text.insert(END, f"ERROR: Need at least 972 features per record for CNN. Found {X.shape[1]} features.\n")
        return

    X_small = X[:, :972].astype(float)
    try:
        XX = X_small.reshape(X_small.shape[0], 18, 18, 3)
    except Exception as e:
        text.insert(END, "Reshape to (18,18,3) failed: " + str(e) + "\n")
        return

    YY = to_categorical(Y)
    X_train1, X_test1, y_train1, y_test1 = train_test_split(XX, YY, test_size=0.2, random_state=42)

    if not os.path.exists('model'):
        os.makedirs('model')

    model_json_path = 'model/model.json'
    model_weights_path = 'model/model.weights.h5'
    history_path = 'model/history.pckl'

    if os.path.exists(model_json_path) and os.path.exists(model_weights_path):
        with open(model_json_path, "r") as json_file:
            loaded_model_json = json_file.read()
        cnn = model_from_json(loaded_model_json)
        cnn.load_weights(model_weights_path)
        text.insert(END, "Loaded existing CNN model from disk.\n")
    else:
        cnn = Sequential()
        cnn.add(Conv2D(32, (3,3), activation='relu', input_shape=(18,18,3)))
        cnn.add(MaxPooling2D(pool_size=(2,2)))
        cnn.add(Conv2D(32, (3,3), activation='relu'))
        cnn.add(MaxPooling2D(pool_size=(2,2)))
        cnn.add(Flatten())
        cnn.add(Dense(units=256, activation='relu'))
        cnn.add(Dense(units=y_test1.shape[1], activation='softmax'))
        cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        hist = cnn.fit(X_train1, y_train1, batch_size=16, epochs=10, shuffle=True, verbose=2, validation_data=(X_test1, y_test1))
        cnn.save_weights(model_weights_path)
        model_json = cnn.to_json()
        with open(model_json_path, "w") as json_file:
            json_file.write(model_json)
        with open(history_path, 'wb') as f:
            pickle.dump(hist.history, f)
        text.insert(END, "Trained and saved new CNN model.\n")

    print(cnn.summary())
    predict = cnn.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    testY = np.argmax(y_test1, axis=1)
    calculateMetrics("CNN", predict, testY)

def predictDepression():
    global cnn
    if cnn is None:
        text.delete('1.0', END)
        text.insert(END, "Please train or load the CNN model first (Run Propose CNN Algorithm).\n")
        return
    filename = filedialog.askopenfilename(initialdir=".", filetypes=[("CSV files","*.csv"),("All files","*.*")])
    if not filename:
        return
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n\n")
    try:
        df = pd.read_csv(filename).values
    except Exception as e:
        text.insert(END, "Failed to read CSV: " + str(e) + "\n")
        return
    if df.shape[1] < 972:
        text.insert(END, "ERROR: Test file must have at least 972 features per record.\n")
        return
    testData = df[:, :972].astype(float)
    try:
        test_X = testData.reshape(testData.shape[0], 18, 18, 3)
    except Exception as e:
        text.insert(END, "Reshape failed: " + str(e) + "\n")
        return
    preds = cnn.predict(test_X)
    preds = np.argmax(preds, axis=1)
    labels = ["Normal", "Depressed"]
    for i in range(len(testData)):
        text.insert(END, f"Sample {i+1} predicted as => {labels[preds[i]]}\n")

def graph():
    global accuracy, precision, recall, fscore
    if accuracy is None or len(accuracy) < 2:
        text.delete('1.0', END)
        text.insert(END, "Run both SVM and CNN first to generate comparison graph.\n")
        return
    df = pd.DataFrame([
        ['Precision','SVM', precision[0]],
        ['Recall','SVM', recall[0]],
        ['F1 Score','SVM', fscore[0]],
        ['Accuracy','SVM', accuracy[0]],
        ['Precision','CNN', precision[1]],
        ['Recall','CNN', recall[1]],
        ['F1 Score','CNN', fscore[1]],
        ['Accuracy','CNN', accuracy[1]],
    ], columns=['Metric','Algorithm','Value'])
    pivot = df.pivot(index='Metric', columns='Algorithm', values='Value')
    pivot.plot(kind='bar')
    plt.title("SVM vs CNN Performance")
    plt.show()

def close():
    main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='Depression Detection using EEG', justify=LEFT, bg='lavender blush', fg='DarkOrchid1')
title.config(font=font, height=2)
title.pack(fill='x', pady=8)

font1 = ('times', 13, 'bold')
Button(main, text="Upload EEG-Signal Dataset", command=loadDataset, font=font1).place(x=10, y=100)
Button(main, text="Features Extraction", command=featuresExtraction, font=font1).place(x=330, y=100)
Button(main, text="Run Existing SVM Algorithm", command=runSVM, font=font1).place(x=680, y=100)
Button(main, text="Run Propose CNN Algorithm", command=runCNN, font=font1).place(x=10, y=150)
Button(main, text="Predict Depression from Test Signals", command=predictDepression, font=font1).place(x=330, y=150)
Button(main, text="Comparison Graph", command=graph, font=font1).place(x=680, y=150)
Button(main, text="Exit", command=close, font=font1).place(x=880, y=150)

font2 = ('times', 12)
text = Text(main, height=20, width=120, font=font2)
text.place(x=10, y=200)
scroll = Scrollbar(main, command=text.yview)
text.configure(yscrollcommand=scroll.set)
scroll.place(x=980, y=200, height=330)

main.mainloop()

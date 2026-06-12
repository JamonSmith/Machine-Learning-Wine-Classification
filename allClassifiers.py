import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import graphviz

from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB

from sklearn.preprocessing import StandardScaler
from IPython.display import display
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.tree import export_graphviz

print(" ")

def LoadData(dataset, randomstate):
    
    wine = pd.read_csv(dataset)
    
    x = wine.drop("quality", axis = 1)
    y = wine["quality"]
    
    xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size = 0.2, stratify = y, random_state = randomstate)
    
    return xTrain, xTest, yTrain, yTest

    
def ConfusionMatrix(yActual, yPredicted, model):
    
    print(f"{model} Confusion Matrix: ")
    print(confusion_matrix(yActual, yPredicted))
    print(" ")

def KNN(randomstate):

    xTrain, xTest, yTrain, yTest = LoadData("wine_data.csv", randomstate)
    
    knn = KNeighborsClassifier(n_neighbors = 9)
    knn.fit(xTrain, yTrain)
    
    trainingprediction = knn.predict(xTrain)
    print("Training Confusion Matrix: ")
    print(confusion_matrix(yTrain, trainingprediction))
    print(" ")
    
    testprediction = knn.predict(xTest)
    print("Test Confusion Matrix: ")
    print(confusion_matrix(yTest, testprediction))
    print(" ")
    
    print("-----------------Test Set Evaluation-----------------")
    print(" ")
    
    wineTest = pd.read_csv("wine_data_test.csv")
    
    wineTestX = wineTest.drop("quality", axis = 1)
    wineTestY = wineTest["quality"]
    
    skf = StratifiedKFold(n_splits = 10, shuffle = True, random_state = randomstate)
    
    scores = cross_val_score(knn, wineTestX, wineTestY, cv = skf)
    
    wineTestPredictions = knn.predict(wineTestX)
    
    print("Data Accuracy: {:.4f}".format(knn.score(wineTestX, wineTestY)))
    print(" ")
    
    print("Cross Validation Scores:")
    print(scores)
    print("Average CV Score: {:.4f}".format(scores.mean()))
    print(" ")
    
    ConfusionMatrix(wineTestY, wineTestPredictions, "K Nearest Neighbor")
    
    print("-----------------------------------------------------")
    
    trainingAccuracy = []
    testAccuracy = []
    
    neighbors_settings = range(1, 11)
        
    for nn in neighbors_settings:    
        
        tempknn = KNeighborsClassifier(n_neighbors = nn)
        tempknn.fit(xTrain, yTrain)
        trainingAccuracy.append(tempknn.score(xTrain, yTrain))
        testAccuracy.append(tempknn.score(xTest, yTest))
    
    plt.plot(neighbors_settings, trainingAccuracy, label = "Training Accuracy")
    plt.plot(neighbors_settings, testAccuracy, label = "Test Accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("N Neighbors")
    plt.legend()
    plt.show()

def SVM(randomstate):
    
    xTrain, xTest, yTrain, yTest = LoadData("wine_data.csv", randomstate)        
    
    svm = LinearSVC(random_state = 0).fit(xTrain, yTrain)
    
    predictions = svm.predict(xTest)
    
    acc = svm.score(xTest, yTest)
    
    print("SVM Predictions: ", predictions)
    print("SVM Accuracy: {:.3f}".format(acc)) 
    
    print("-----------------Test Set Evaluation-----------------")
    print(" ")
    
    wineTest = pd.read_csv("wine_data_test.csv")
    
    wineTestX = wineTest.drop("quality", axis = 1)
    wineTestY = wineTest["quality"]
    
    skf = StratifiedKFold(n_splits = 10, shuffle = True, random_state = randomstate)
    
    scores = cross_val_score(svm, wineTestX, wineTestY, cv = skf)
    
    wineTestPredictions = svm.predict(wineTestX)
    
    print("Data Accuracy: {:.4f}".format(svm.score(wineTestX, wineTestY)))
    print(" ")
    
    print("Cross Validation Scores:")
    print(scores)
    print("Average CV Score: {:.4f}".format(scores.mean()))
    print(" ")
    
    ConfusionMatrix(wineTestY, wineTestPredictions, "Support Vector Machine")
    
def NBC(randomstate):
        
    print("--------Split into Testing and Training Sets---------")
    print(" ")
        
    xTrain, xTest, yTrain, yTest = LoadData("wine_data.csv", randomstate)        
    
    nb = GaussianNB().fit(xTrain, yTrain)
    
    print("NBC Training Score: {:.3f}".format(nb.score(xTrain, yTrain)))
    print("NBC Test Score: {:.3f}".format(nb.score(xTest, yTest)))
    print(" ")
    
    wineTrainingPredictions = nb.predict(xTrain)
    
    print("Training Confusion Matrix: ")
    ConfusionMatrix(yTrain, wineTrainingPredictions, "Naive Bayes Classifier")
    print(" ")
    
    wineTestPredictions = nb.predict(xTest)
    
    print("Test Confusion Matrix: ")
    ConfusionMatrix(yTest, wineTestPredictions, "Naive Bayes Classifier")
    print(" ")
    
    print("-----------------Test Set Evaluation-----------------")
    print(" ")
    
    wineTest = pd.read_csv("wine_data_test.csv")
    
    wineTestX = wineTest.drop("quality", axis = 1)
    wineTestY = wineTest["quality"]
    
    wineTestPredictions = nb.predict(wineTestX)
    
    print("Wine Test Set Accuracy: {:.4f}".format(nb.score(wineTestX, wineTestY)))
    ConfusionMatrix(wineTestY, wineTestPredictions, "Naive Bayes Classifier")
    print(" ")
    
    print("-----------------Test Set Evaluation-----------------")
    print(" ")

    wine = pd.read_csv("wine_data.csv")
    
    x = wine.drop("quality", axis = 1)
    y = wine["quality"]
    
    skf = StratifiedKFold(n_splits = 10, shuffle = True, random_state = randomstate)
    
    scores = cross_val_score(nb, x, y, cv = skf)
    
    print("Cross Validation Scores:")
    print(scores)
    print("Average CV Score: {:.4f}".format(scores.mean()))
    print(" ")
    
    ConfusionMatrix(wineTestY, wineTestPredictions, "Naive Bayes Classifier")
    
def DecisionTree(randomstate, maxdepth):
    
    xTrain, xTest, yTrain, yTest = LoadData("wine_data.csv", randomstate)
    
    tree = DecisionTreeClassifier(max_depth = maxdepth, random_state = randomstate)
    tree.fit(xTrain, yTrain)
    
    wine = pd.read_csv("wine_data.csv")
    
    wineX = wine.drop("quality", axis = 1)
    wineY = wine["quality"]
    
    skf = StratifiedKFold(n_splits = 10, shuffle = True, random_state = randomstate)
    
    scores = cross_val_score(tree, wineX, wineY, cv = skf)
    
    print("Training Set Score: {:.3f}".format(tree.score(xTrain, yTrain)))
    print("Test Set Score: {:.3f}".format(tree.score(xTest, yTest)))
    print(" ")
    
    print("Cross Validation Scores:")
    print(scores)
    print("Average CV Score: {:.4f}".format(scores.mean()))
    print(" ")
    
    
    trainingprediction = tree.predict(xTrain)
    print("Training Confusion Matrix: ")
    print(confusion_matrix(yTrain, trainingprediction))
    print(" ")
    
    testprediction = tree.predict(xTest)
    print("Test Confusion Matrix: ")
    print(confusion_matrix(yTest, testprediction))
    print(" ")
    
    print("-----------------Test Set Evaluation-----------------")
    print(" ")
    
    wineTest = pd.read_csv("wine_data_test.csv")
    
    wineTestX = wineTest.drop("quality", axis = 1)
    wineTestY = wineTest["quality"]
    
    skf = StratifiedKFold(n_splits = 10, shuffle = True, random_state = randomstate)
    
    scores = cross_val_score(tree, wineTestX, wineTestY, cv = skf)
    
    wineTestPredictions = tree.predict(wineTestX)
    
    print("Data Accuracy: {:.4f}".format(tree.score(wineTestX, wineTestY)))
    print(" ")
    
    print("Cross Validation Scores:")
    print(scores)
    print("Average CV Score: {:.4f}".format(scores.mean()))
    print(" ")
    
    ConfusionMatrix(wineTestY, wineTestPredictions, "Decision Tree")
    
    print("-----------------------------------------------------")
    
    trainingAccuracy = []
    testAccuracy = []
    
    depth_settings = range(1, 13)
    
    for md in depth_settings:
        
        temptree = DecisionTreeClassifier(max_depth = md, random_state = randomstate)
        temptree.fit(xTrain, yTrain)
        trainingAccuracy.append(temptree.score(xTrain, yTrain))
        testAccuracy.append(temptree.score(xTest, yTest))
    
    plt.plot(depth_settings, trainingAccuracy, label = "Training Accuracy")
    plt.plot(depth_settings, testAccuracy, label = "Test Accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Max Depth")
    plt.legend()
    plt.show() 
    
def main():
    
    NBC(0)
    
if __name__ == "__main__":
    main()
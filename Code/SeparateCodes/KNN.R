library(MASS)
library(pROC)
library(readxl)
library(randomForest)
library(readr)
library(class)
library(caret)

# -------
# KNN
# -------

tune.knn(X,Y, k=1:50)
kvalues <- rep(0,50)
kAUC <- rep(0,50)

for(i in 1:50){
  raisin.knn <- knn(X[train,], X[test,],Y[train], k=i)
  kvalues[i] <- confusionMatrix(raisin.knn, Y[test])$overall['Accuracy']
  roc.raisins.knn = roc(Y[test], as.numeric(as.factor(raisin.knn)))
  kAUC[i] <- auc(roc.raisins.knn)
}
plot(kvalues, type = 'l', xlab = "k", ylab = "Accuracy")
plot(kAUC, type = 'l', xlab = "k", ylab = "AUC")

k <- which.max(kvalues)

raisin.knn.36 <- knn(X[train,], X[test,],Y[train], k=k)
knn.matrix.36 <- confusionMatrix(raisin.knn.36, Y[test])

roc.raisins.knn.36 = roc(Y[test], as.numeric(as.factor(raisin.knn.36)))
auc(roc.raisins.knn.36)
plot(roc.raisins.knn.36, main ="ROC curve -- KNN, k = 36")

k <- 40

raisin.knn.40 <- knn(X[train,], X[test,],Y[train], k=k)
knn.matrix.40 <- confusionMatrix(raisin.knn.40, Y[test])

roc.raisins.knn.40 = roc(Y[test], as.numeric(as.factor(raisin.knn.40)))
auc(roc.raisins.knn.40)
plot(roc.raisins.knn.40, main ="ROC curve -- KNN, k = 40")
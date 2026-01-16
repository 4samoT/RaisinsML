library(MASS)
library(pROC)
library(readxl)
library(randomForest)
library(readr)
library(class)
library(caret)

# ------------------------------------
# ANALISE LINEAR DISCRIMINANTE
# ------------------------------------
raisin.lda <- lda(x = X[train,],grouping = Y[train])
head(raisin.lda)

confusionMatrix(predict(raisin.lda, newdata = X[train,])$class, Y[train])
confusionMatrix(predict(raisin.lda, newdata = X[test,])$class, Y[test])

plot(predict(raisin.lda, newdata = X[train,])$x,col= as.numeric(Y[train]),pch =19,
     xlab = "Index", ylab = "LD1", main = "LDA")
legend("topright", legend = levels(Y[train]), col = 1:2, pch = 19)

roc.raisins.lda = roc(Y[test], predict(raisin.lda, X[test,],type = "response")$posterior[,1])
roc.raisins.lda.train = roc(Y[train], predict(raisin.lda, X[train,],type = "response")$posterior[,1])
auc(roc.raisins.lda)
auc(roc.raisins.lda.train)
plot(roc.raisins.lda, main ="ROC curve - Test Set (LDA)", col = 'red')
plot(roc.raisins.lda.train, main ="ROC curve - Train Set (LDA)", col = 'blue')

# ------------------------------------
# ANALISE QUADRATICA DISCRIMINANTE
# ------------------------------------
raisin.qda <- qda(x = X[train,],grouping = Y[train])

confusionMatrix(predict(raisin.qda, newdata = X[train,])$class, Y[train])
confusionMatrix(predict(raisin.qda, newdata = X[test,])$class, Y[test])

roc.raisins.qda = roc(Y[test], predict(raisin.qda, X[test,],type = "response")$posterior[,1])
auc(roc.raisins.qda)
plot(roc.raisins.qda, main ="ROC curve - Test Set (QDA)", col = 'red')

roc.raisins.qda.train = roc(Y[train], predict(raisin.qda, X[train,],type = "response")$posterior[,1])
auc(roc.raisins.qda.train)
plot(roc.raisins.qda.train, main ="ROC curve - Train Set (QDA)", col = 'blue')

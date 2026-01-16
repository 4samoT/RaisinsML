library(MASS)
library(pROC)
library(readxl)
library(randomForest)
library(readr)
library(class)
library(caret)

# --------------------
# REGRESSAO LOGISTICA
# --------------------

gl = glm(Y[train]~., data=X[train,],family=binomial)
summary(gl)

gl.predict.train = predict(gl,newdata=X[train,],type="response")
gl.predict.test = predict(gl,newdata=X[test,],type="response")

gl.predict.train  <- ifelse(gl.predict.train >0.5, "Kecimen", "Besni")
gl.predict.test  <- ifelse(gl.predict.test >0.5, "Kecimen", "Besni")

confusionMatrix(as.factor(gl.predict.train), Y[train])
confusionMatrix(as.factor(gl.predict.test), Y[test])

roc.raisins.gl = roc(Y[test], predict(gl, X[test,],type = "response"))
auc(roc.raisins.gl)
plot(roc.raisins.gl, main ="ROC curve - Test Set (RL)", col = 'red')

roc.raisins.gl.train = roc(Y[train], predict(gl, X[train,],type = "response"))
auc(roc.raisins.gl.train)
plot(roc.raisins.gl, main ="ROC curve - Train Set (RL)", col = 'blue')
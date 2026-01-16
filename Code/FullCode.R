##################################################################
##################################################################
##          RAISINS DATASET (CLASSIFICACAO DE PASSAS)           ##
##################################################################
##################################################################
##   APLICACAO DE TECNICAS DE DATA MINING PARA CLASSIFICACAO    ##
##################################################################
##          TOMAS MOREIRA FERREIRA - 202006594 - M:CC           ##
##          ANA ISABEL RODRIGUES   – 202004868 - M:EM           ##
##################################################################
##################################################################

# -------------------------
# INICIALIZACAO DO DATASET
# ------------------------

library(MASS)

#Criacao do dataset
library(readxl)
library(pROC)
library(writexl)

Raisin_Dataset <- read_xlsx('Raisin_Dataset.xlsx')

#X - dataset without class, Y - class
X <- Raisin_Dataset[,-c(8)]
Y <- as.factor(Raisin_Dataset$Class)
X[,1:7] <- scale(X[,1:7]) 

#Training and testing values
set.seed(123)
train.length = round(length(Raisin_Dataset$Area) * 0.7)

rd <- sample(1:length(Raisin_Dataset$Area))
train <- rd[1:train.length]
test <- rd[(train.length + 1):length(Raisin_Dataset$Area)]

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = TRUE)
}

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

# ------------------------
# DECISION TREE
# ------------------------
library(tree)
library(rpart)
library(rpart.plot)

# Parte 1: Inicialização dos dados
# --------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/DecisionTree"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_DT <- data.frame(Distribution = character(),
                         Optimal_CP = numeric(),
                         Train_Accuracy = numeric(),
                         Train_Precision = numeric(),
                         Train_Recall = numeric(),
                         Train_Specificity = numeric(),
                         Train_AUC = numeric(),
                         Test_Accuracy = numeric(),
                         Test_Precision = numeric(),
                         Test_Recall = numeric(),
                         Test_Specificity = numeric(),
                         Test_AUC = numeric(),
                         stringsAsFactors = FALSE)

varsNames <- c("Optimal_CP", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_DT <- rbind(results_DT,varsNames)

# Parte 2: Obtencao do melhor parametro de complexidade
# -----------------------------------------------------
# Criacao de sequencia de candidatos a cp otimo
cp_values <- seq(0.001, 0.1, by = 0.001)

# Inicializacao do vetor para os erros estimados por validacao cruzada
cv_errors <- numeric(length(cp_values))
error_percentages <- numeric(length(cp_values))

# Efetuar validacao cruzada para cada candidato
for (i in seq_along(cp_values)) {
  dt_model <- rpart(Class ~ ., data = train_data, method = "class", cp = cp_values[i])
  cv_errors[i] <- dt_model$cptable[which.min(dt_model$cptable[, "xerror"]), "xerror"]
  error_percentages[i] <- (cv_errors[i] / nrow(train_data)) * 100
}

# Encontrar candidato com o menor erro calculado
optimal_cp <- cp_values[which.min(cv_errors)]
cat("Optimal Complexity Parameter (cp):", optimal_cp, "\n")

# Encontrar erro percentual do candidato com menor erro
optimal_error_percentage <- error_percentages[which.min(cv_errors)]
cat("Error Percentage for Optimal CP:", round(optimal_error_percentage, 3), "%\n")

# Parte 3: Geracao da Arvore de Decisao com cp otimo
# --------------------------------------------------
# Treina o modelo de decisao da arvore
dt_model_train <- rpart(Class ~ ., data = train_data, method = "class", cp = optimal_cp)
dt_model_test <- rpart(Class ~ ., data = test_data, method = "class", cp = optimal_cp)

# Especificar caminho para guardar o plot
plot_file <- paste0(dir_path, '/DecisionTreePlot_Train.png')

# Faz plot da arvore de decisao e salva no diretório especificado
png(plot_file)
prp(dt_model_train, type = 2, extra = 2, main = "Decision Tree for Raisins [Train]", fallen.leaves = TRUE)
dev.off()

# Especificar caminho para guardar o plot
plot_file <- paste0(dir_path, '/DecisionTreePlot_Test.png')

# Faz plot da arvore de decisao e salva no diretório especificado
png(plot_file)
prp(dt_model_test, type = 2, extra = 2, main = "Decision Tree for Raisins [Test]", fallen.leaves = TRUE)
dev.off()

# Parte 4: Pos-analise dos resultados via matrizes de confusao
# ------------------------------------------------------------
# Previsoes sobre o conjunto de treino
train_predictionsDT <- predict(dt_model_train, newdata = train_data, type = "class")

# Matriz de Confusao sobre o conjunto de treino
train_conf_matrixDT <- table(train_predictionsDT, train_data$Class)
print("Confusion Matrix:")
print(train_conf_matrixDT)

# Calcular accuracy/acuracia, precision/precisao, recall/sensitividade e specificity/especificidade
train_accuracyDT <- sum(diag(train_conf_matrixDT)) / sum(train_conf_matrixDT)
train_precisionDT <- train_conf_matrixDT[2, 2] / sum(train_conf_matrixDT[, 2])
train_recallDT <- train_conf_matrixDT[2, 2] / sum(train_conf_matrixDT[2,])
train_specificityDT <- train_conf_matrixDT[1, 1] / sum(train_conf_matrixDT[1, ])

print(paste("Acuracia:", round(train_accuracyDT, 2)))
print(paste("Precisao:", round(train_precisionDT, 2)))
print(paste("Sensitividade:", round(train_recallDT, 2)))
print(paste("Especificidade:", round(train_specificityDT, 2)))

# ---------------

# Previsoes sobre o conjunto de teste
test_predictionsDT <- predict(dt_model_test, newdata = test_data, type = "class")

# Matriz de Confusao sobre o conjunto de teste
test_conf_matrixDT <- table(test_predictionsDT, test_data$Class)
print("Confusion Matrix:")
print(test_conf_matrixDT)

# Calcular accuracy/acuracia, precision/precisao, recall/sensitividade e specificity/especificidade
test_accuracyDT <- sum(diag(test_conf_matrixDT)) / sum(test_conf_matrixDT)
test_precisionDT <- test_conf_matrixDT[2, 2] / sum(test_conf_matrixDT[, 2])
test_recallDT <- test_conf_matrixDT[2, 2] / sum(test_conf_matrixDT[2,])
test_specificityDT <- test_conf_matrixDT[1, 1] / sum(test_conf_matrixDT[1, ])

print(paste("Acuracia:", round(test_accuracyDT, 2)))
print(paste("Precisao:", round(test_precisionDT, 2)))
print(paste("Sensitividade:", round(test_recallDT, 2)))
print(paste("Especificidade:", round(test_specificityDT, 2)))

# Parte 5: Geracao da Curva ROC e AUC
# ------------------------------------
# Conversao da variavel objetivo de character para factor
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Treino do modelo da arvore de decisao
rpart_model_train <- rpart(Class ~ ., data = train_data, method = "class")

# Train Data
# Previsoes sobre o conjunto de treino
train_probabilitiesDT <- predict(rpart_model_train, newdata = train_data)[, 2]

# Criacao da curva ROC
roc_trainDT <- roc(train_data$Class, train_probabilitiesDT, levels = c('Kecimen', 'Besni'))

# Especificar caminho para guardar a curva
auc_file <- paste0(dir_path, '/DecisionTree_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainDT, main = "Decision Tree - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainDT), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor da AUC
cat("AUC - Training Set:", auc(roc_trainDT), "\n")

# Test Data
# Treino do modelo da arvore de decisao
rpart_model_test <- rpart(Class ~ ., data = test_data, method = "class")

# Previsoes sobre o conjunto de teste
test_probabilitiesDT <- predict(rpart_model_test, newdata = test_data)[, 2]

# Criacao da curva ROC
roc_testDT <- roc(test_data$Class, test_probabilitiesDT, levels = c('Kecimen', 'Besni'))

# Especificar caminho para guardar a curva
auc_file <- paste0(dir_path, '/DecisionTree_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testDT, main = "Decision Tree - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testDT), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor da AUC
cat("AUC - Testing Set:", auc(roc_testDT), "\n")

#Guardar resultados do uso do método para futura consulta
results_DT <- rbind(results_DT, c(optimal_cp, train_accuracyDT, train_precisionDT, train_recallDT, 
                                  train_specificityDT, auc(roc_trainDT), test_accuracyDT, 
                                  test_precisionDT, test_recallDT, test_specificityDT, auc(roc_testDT)))

# Output dos resultados todos
print(results_DT)

# Exportar results_Boosting para Excel
write_xlsx(results_DT, path = paste0(dir_path, "/DT_results.xlsx"))


# --------------------------------
# BAGGING METHOD
# --------------------------------
library(ipred)

# Parte 1: Tratamento dos dados
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/Bagging"
if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_Bagging <- data.frame(Train_Accuracy = numeric(),
                              Train_Precision = numeric(),
                              Train_Recall = numeric(),
                              Train_Specificity = numeric(),
                              Train_AUC = numeric(),
                              Test_Accuracy = numeric(),
                              Test_Precision = numeric(),
                              Test_Recall = numeric(),
                              Test_Specificity = numeric(),
                              Test_AUC = numeric(),
                              stringsAsFactors = FALSE)

varsNames_Bagging <- c("Train_Accuracy", "Train_Precision", "Train_Recall",
                       "Train_Specificity", "Train_AUC", "Test_Accuracy",
                       "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_Bagging <- rbind(results_Bagging, varsNames_Bagging)

# Parte 2: Criacao do modelo de Bagging
# ---------------------------------------
bagging_model_train <- bagging(Class ~ ., data = train_data)
bagging_model_test <- bagging(Class ~ ., data = test_data)

# Parte 3: Avaliacao do Bagging via Matrizes de Contingencia
# ----------------------------------------------------------
# Previsoes para o dataset de treino
train_predictions_Bagging <- predict(bagging_model_train, newdata = train_data)

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrix_Bagging <- table(train_predictions_Bagging, train_data$Class)
print("Matriz de Contingencia - Train Set (Bagging):")
print(train_conf_matrix_Bagging)

# Calculo das metricas de performance para o dataset de treino
train_accuracy_Bagging <- sum(diag(train_conf_matrix_Bagging)) / sum(train_conf_matrix_Bagging)
train_precision_Bagging <- train_conf_matrix_Bagging[2, 2] / sum(train_conf_matrix_Bagging[, 2])
train_recall_Bagging <- train_conf_matrix_Bagging[2, 2] / sum(train_conf_matrix_Bagging[2, ])
train_specificity_Bagging <- train_conf_matrix_Bagging[1, 1] / sum(train_conf_matrix_Bagging[1, ])

cat("Acuracia - Train Set (Bagging):", round(train_accuracy_Bagging, 2), "\n")
cat("Precisao - Train Set (Bagging):", round(train_precision_Bagging, 2), "\n")
cat("Sensitividade - Train Set (Bagging):", round(train_recall_Bagging, 2), "\n")
cat("Especificidade - Train Set (Bagging):", round(train_specificity_Bagging, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictions_Bagging <- predict(bagging_model_test, newdata = test_data)

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrix_Bagging <- table(test_predictions_Bagging, test_data$Class)
print("Matriz de Contingencia - Test Set (Bagging):")
print(test_conf_matrix_Bagging)

# Calculo das metricas de performance para o dataset de teste
test_accuracy_Bagging <- sum(diag(test_conf_matrix_Bagging)) / sum(test_conf_matrix_Bagging)
test_precision_Bagging <- test_conf_matrix_Bagging[2, 2] / sum(test_conf_matrix_Bagging[, 2])
test_recall_Bagging <- test_conf_matrix_Bagging[2, 2] / sum(test_conf_matrix_Bagging[2, ])
test_specificity_Bagging <- test_conf_matrix_Bagging[1, 1] / sum(test_conf_matrix_Bagging[1, ])

cat("Acuracia - Test Set (Bagging):", round(test_accuracy_Bagging, 2), "\n")
cat("Precisao - Test Set (Bagging):", round(test_precision_Bagging, 2), "\n")
cat("Sensitividade - Test Set (Bagging):", round(test_recall_Bagging, 2), "\n")
cat("Especificidade - Test Set (Bagging):", round(test_specificity_Bagging, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilities_Bagging <- predict(bagging_model_train, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_train_Bagging <- roc(train_data$Class, train_probabilities_Bagging, levels = c('Kecimen', 'Besni'))

auc_file_Bagging_train <- paste0(dir_path, '/Bagging_AUC_Train.png')

# Plot da Curva ROC
png(auc_file_Bagging_train)
plot(roc_train_Bagging, main = "Bagging - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_train_Bagging), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Bagging):", auc(roc_train_Bagging), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de teste
test_probabilities_Bagging <- predict(bagging_model_test, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_test_Bagging <- roc(test_data$Class, test_probabilities_Bagging, levels = c('Kecimen', 'Besni'))

auc_file_Bagging_test <- paste0(dir_path, '/Bagging_AUC_Test.png')

# Plot da Curva ROC
png(auc_file_Bagging_test)
plot(roc_test_Bagging, main = "Bagging - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_test_Bagging), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Bagging):", auc(roc_test_Bagging), "\n")

# Guardar resultados do uso do método para futura consulta
results_Bagging <- rbind(results_Bagging, c(train_accuracy_Bagging, train_precision_Bagging, train_recall_Bagging,
                                            train_specificity_Bagging, auc(roc_train_Bagging), test_accuracy_Bagging,
                                            test_precision_Bagging, test_recall_Bagging, test_specificity_Bagging, auc(roc_test_Bagging)))

# Output dos resultados todos
print(results_Bagging)

# Exportar results_Bagging para Excel
write_xlsx(results_Bagging, path = paste0(dir_path, "/Bagging_Results.xlsx"))


# --------------------------------
# BAGGING - RANDOM FOREST
# --------------------------------
library(randomForest)

# Parte 1: Tratamento dos dados
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BaggingRF"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_RF <- data.frame(Train_Accuracy = numeric(),
                         Train_Precision = numeric(),
                         Train_Recall = numeric(),
                         Train_Specificity = numeric(),
                         Train_AUC = numeric(),
                         Test_Accuracy = numeric(),
                         Test_Precision = numeric(),
                         Test_Recall = numeric(),
                         Test_Specificity = numeric(),
                         Test_AUC = numeric(),
                         stringsAsFactors = FALSE)

varsNames <- c("Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_RF <- rbind(results_RF,varsNames)

# Parte 2: Criacao do modelo
# ---------------------------------------
# Treinar modelo e retornar melhor AUC
# Train Dataset
train_rf_model <- function(mtry, nodesize, ntree) {
  rf_model <- randomForest(Class ~ ., data = train_data)
  train_probabilities <- predict(rf_model, newdata = train_data, type = "prob")[, 2]
  roc_train <- roc(train_data$Class, train_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_train))
}
# Test Dataset
test_rf_model <- function(mtry, nodesize, ntree) {
  test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
  rf_model <- randomForest(Class ~ ., data = test_data)
  test_probabilities <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
  roc_test <- roc(test_data$Class, test_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_test))
}

# Treinar modelo final de treino
final_train_rf_model <- randomForest(Class ~ ., data = train_data)

# Converter 'Class' para factor com dois níveis (as duas alternativas de classificacao)
# de modo a se poder efetuar a classificacao binaria
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))

# Treinar modelo final de teste
final_test_rf_model <- randomForest(Class ~ ., data = test_data)

# Parte 3: Avaliacao do Bagging via Matrizes de Contingencia
# ----------------------------------------------------------
# Previsoes para o dataset de treino
train_predictionsRF <- predict(final_train_rf_model, newdata = train_data, type = "response")

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrixRF <- table(train_predictionsRF, train_data$Class)
print("Matriz de Contingencia - Train Set (Bagging):")
print(train_conf_matrixRF)

# Calculo das metricas de performance para o dataset de treino
train_accuracyRF <- sum(diag(train_conf_matrixRF)) / sum(train_conf_matrixRF)
train_precisionRF <- train_conf_matrixRF[2, 2] / sum(train_conf_matrixRF[, 2])
train_recallRF <- train_conf_matrixRF[2, 2] / sum(train_conf_matrixRF[2,])
train_specificityRF <- train_conf_matrixRF[1, 1] / sum(train_conf_matrixRF[1, ])

cat("Acuracia - Train Set (Bagging):", round(train_accuracyRF, 2), "\n")
cat("Precisao - Train Set (Bagging):", round(train_precisionRF, 2), "\n")
cat("Sensitividade - Train Set (Bagging):", round(train_recallRF, 2), "\n")
cat("Especificidade - Train Set (Bagging):", round(train_specificityRF, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictionsRF <- predict(final_test_rf_model, newdata = test_data, type = "response")

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrixRF <- table(test_predictionsRF, test_data$Class)
print("Matriz de Contingencia - Test Set (Bagging):")
print(test_conf_matrixRF)

# Calculo das metricas de performance para o dataset de teste
test_accuracyRF <- sum(diag(test_conf_matrixRF)) / sum(test_conf_matrixRF)
test_precisionRF <- test_conf_matrixRF[2, 2] / sum(test_conf_matrixRF[, 2])
test_recallRF <- test_conf_matrixRF[2, 2] / sum(test_conf_matrixRF[2,])
test_specificityRF <- test_conf_matrixRF[1, 1] / sum(test_conf_matrixRF[1, ])

cat("Acuracia - Test Set (Bagging):", round(test_accuracyRF, 2), "\n")
cat("Precisao - Test Set (Bagging):", round(test_precisionRF, 2), "\n")
cat("Sensitividade - Test Set (Bagging):", round(test_recallRF, 2), "\n")
cat("Especificidade - Test Set (Bagging):", round(test_specificityRF, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilitiesRF <- predict(final_train_rf_model, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_trainRF <- roc(train_data$Class, train_probabilitiesRF, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RF_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainRF, main = "Random Forest - ROC Curve - Test Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainRF), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Bagging):", auc(roc_trainRF), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de treino
test_probabilitiesRF <- predict(final_test_rf_model, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_testRF <- roc(test_data$Class, test_probabilitiesRF, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RF_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testRF, main = "Random Forest - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testRF), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Bagging):", auc(roc_testRF), "\n")

#Guardar resultados do uso do método para futura consulta
results_RF <- rbind(results_RF, c(train_accuracyRF, train_precisionRF, train_recallRF, 
                                  train_specificityRF, auc(roc_trainRF), test_accuracyRF, 
                                  test_precisionRF, test_recallRF, test_specificityRF, auc(roc_testRF)))

# Output dos resultados todos
print(results_RF)

# Exportar results_Boosting para Excel
write_xlsx(results_RF, path = paste0(dir_path, "/RF_results.xlsx"))


# ------------------------------------------------
# BAGGING - RANDOM FOREST - C/ TUNING MAX
# ------------------------------------------------
library(randomForest)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/RFTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = TRUE)
}

# DataFrame para guardar os resultados futuros
results_RFTunedMax <- data.frame(Train_mtry = numeric(),
                                 Train_nodesize = numeric(),
                                 Train_ntree = numeric(),
                                 Train_Accuracy = numeric(),
                                 Train_Precision = numeric(),
                                 Train_Recall = numeric(),
                                 Train_Specificity = numeric(),
                                 Train_AUC = numeric(),
                                 Test_mtry = numeric(),
                                 Test_nodesize = numeric(),
                                 Test_ntree = numeric(),
                                 Test_Accuracy = numeric(),
                                 Test_Precision = numeric(),
                                 Test_Recall = numeric(),
                                 Test_Specificity = numeric(),
                                 Test_AUC = numeric(),
                                 stringsAsFactors = FALSE)

varsNames <- c("Train_mTry", "Train_nodeSize", "Train_ntree", "Train_Accuracy",
               "Train_Precision", "Train_Recall", "Train_Specificity", "Train_AUC", 
               "Test_mTry", "Test_nodeSize", "Test_ntree", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_RFTunedMax <- rbind(results_RFTunedMax,varsNames)

# Parte 1: Obter melhores hiperparametros
# ---------------------------------------
# Treinar modelo e retornar melhor AUC
# Train Dataset
train_RFTunedMax_model <- function(mtry, nodesize, ntree) {
  rf_model <- randomForest(Class ~ ., data = train_data, mtry = mtry, nodesize = nodesize, ntree = ntree)
  train_probabilities <- predict(rf_model, newdata = train_data, type = "prob")[, 2]
  roc_train <- roc(train_data$Class, train_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_train))
}
# Test Dataset
test_RFTunedMax_model <- function(mtry, nodesize, ntree) {
  test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
  rf_model <- randomForest(Class ~ ., data = test_data, mtry = mtry, nodesize = nodesize, ntree = ntree)
  test_probabilities <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
  roc_test <- roc(test_data$Class, test_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_test))
}

# Definir candidatos
mtry_values <- c(2, 4, 6, 8, 10)            # Nº de vars aleatoriamente usadas como amostras a cada split
nodesize_values <- c(1, 5, 10, 15, 20)      # Tamanho mininmo das folhas da arvore
ntree_values <- c(100, 150, 200, 250, 300)  # Nº de arvores

# Encontrar hiperparametros otimos atraves de Grid Search
# Train Dataset
best_train_RFTunedMax_auc <- 0
best_train_RFTunedMax_params <- c()

for (mtry in mtry_values) {
  for (nodesize in nodesize_values) {
    for (ntree in ntree_values) {
      auc_value <- train_RFTunedMax_model(mtry, nodesize, ntree)
      
      if (auc_value > best_train_RFTunedMax_auc) {
        best_train_RFTunedMax_auc <- auc_value
        best_train_RFTunedMax_params <- c(mtry = mtry, nodesize = nodesize, ntree = ntree)
      }
    }
  }
}

cat("Melhor AUC:", best_train_RFTunedMax_auc, "\n")
cat("Melhores Parametros:", best_train_RFTunedMax_params, "\n")

# -------
# Test Dataset
best_test_RFTunedMax_auc <- 0
best_test_RFTunedMax_params <- c()

for (mtry in mtry_values) {
  for (nodesize in nodesize_values) {
    for (ntree in ntree_values) {
      auc_value <- test_RFTunedMax_model(mtry, nodesize, ntree)
      
      if (auc_value > best_test_RFTunedMax_auc) {
        best_test_RFTunedMax_auc <- auc_value
        best_test_RFTunedMax_params <- c(mtry = mtry, nodesize = nodesize, ntree = ntree)
      }
    }
  }
}

cat("Melhor AUC:", best_test_RFTunedMax_auc, "\n")
cat("Melhores Parametros:", best_test_RFTunedMax_params, "\n")

# Parte 2: Treinar modelo final com hiperparametros otimos
# -------------------------------------------------------
final_train_RFTunedMax_model <- randomForest(Class ~ ., data = train_data, mtry = best_train_RFTunedMax_params[["mtry"]], nodesize = best_train_RFTunedMax_params[["nodesize"]], ntree = best_train_RFTunedMax_params[["ntree"]])

# Convert 'Class' to factor with two levels for binary classification
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
final_test_RFTunedMax_model <- randomForest(Class ~ ., data = test_data, mtry = best_test_RFTunedMax_params[["mtry"]], nodesize = best_test_RFTunedMax_params[["nodesize"]], ntree = best_test_RFTunedMax_params[["ntree"]])

# Parte 3: Avaliacao das Random Forests via Matrizes de Contingencia
# -------------------------------------------------------------------
# Previsoes para o dataset de treino
train_predictionsRFTunedMax <- predict(final_train_RFTunedMax_model, newdata = train_data, type = "response")

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrixRFTunedMax <- table(train_predictionsRFTunedMax, train_data$Class)
print("Matriz de Contingencia - Train Set (Random Forests c/ Tuning Max):")
print(train_conf_matrixRFTunedMax)

# Calculo das metricas de performance para o dataset de treino
train_accuracyRFTunedMax <- sum(diag(train_conf_matrixRFTunedMax)) / sum(train_conf_matrixRFTunedMax)
train_precisionRFTunedMax <- train_conf_matrixRFTunedMax[2, 2] / sum(train_conf_matrixRFTunedMax[, 2])
train_recallRFTunedMax <- train_conf_matrixRFTunedMax[2, 2] / sum(train_conf_matrixRFTunedMax[2,])
train_specificityRFTunedMax <- train_conf_matrixRFTunedMax[1, 1] / sum(train_conf_matrixRFTunedMax[1, ])

cat("Acuracia - Train Set (Random Forests c/ Tuning Max):", round(train_accuracyRFTunedMax, 2), "\n")
cat("Precisao - Train Set (Random Forests c/ Tuning Max):", round(train_precisionRFTunedMax, 2), "\n")
cat("Sensitividade - Train Set (Random Forests c/ Tuning Max):", round(train_recallRFTunedMax, 2), "\n")
cat("Especificidade - Train Set (Random Forests c/ Tuning Max):", round(train_specificityRFTunedMax, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictionsRFTunedMax<- predict(final_test_RFTunedMax_model, newdata = test_data, type = "response")

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrixRFTunedMax<- table(test_predictionsRFTunedMax, test_data$Class)
print("Matriz de Contingencia - Test Set (Random Forests c/ Tuning Max):")
print(test_conf_matrixRFTunedMax)

# Calculo das metricas de performance para o dataset de teste
test_accuracyRFTunedMax<- sum(diag(test_conf_matrixRFTunedMax)) / sum(test_conf_matrixRFTunedMax)
test_precisionRFTunedMax<- test_conf_matrixRFTunedMax[2, 2] / sum(test_conf_matrixRFTunedMax[, 2])
test_recallRFTunedMax<- test_conf_matrixRFTunedMax[2, 2] / sum(test_conf_matrixRFTunedMax[2,])
test_specificityRFTunedMax<- test_conf_matrixRFTunedMax[1, 1] / sum(test_conf_matrixRFTunedMax[1, ])

cat("Acuracia - Test Set (Random Forests c/ Tuning Max):", round(test_accuracyRFTunedMax, 2), "\n")
cat("Precisao - Test Set (Random Forests c/ Tuning Max):", round(test_precisionRFTunedMax, 2), "\n")
cat("Sensitividade - Test Set (Random Forests c/ Tuning Max):", round(test_recallRFTunedMax, 2), "\n")
cat("Especificidade - Test Set (Random Forests c/ Tuning Max):", round(test_specificityRFTunedMax, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilitiesRFTunedMax<- predict(final_train_RFTunedMax_model, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_trainRFTunedMax<- roc(train_data$Class, train_probabilitiesRFTunedMax, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RFTunedMax_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainRFTunedMax, main = "Random Forest c/ Tuning Max - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainRFTunedMax), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Random Forests c/ Tuning Max):", auc(roc_trainRFTunedMax), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de treino
test_probabilitiesRFTunedMax <- predict(final_test_RFTunedMax_model, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_testRFTunedMax <- roc(test_data$Class, test_probabilitiesRFTunedMax, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RFTunedMax_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testRFTunedMax, main = "Random Forest c/ Tuning Max - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testRFTunedMax), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Random Forests c/ Tuning Max):", auc(roc_testRFTunedMax), "\n")

#Guardar resultados do uso do método para futura consulta
results_RFTunedMax <- rbind(results_RFTunedMax,
                            c(best_train_RFTunedMax_params[["mtry"]], best_train_RFTunedMax_params[["nodesize"]],
                              best_train_RFTunedMax_params[["ntree"]], train_accuracyRFTunedMax, train_precisionRFTunedMax, 
                              train_recallRFTunedMax, train_specificityRFTunedMax, auc(roc_trainRFTunedMax),
                              best_test_RFTunedMax_params[["mtry"]], best_test_RFTunedMax_params[["nodesize"]],
                              best_test_RFTunedMax_params[["ntree"]], test_accuracyRFTunedMax, test_precisionRFTunedMax,
                              test_recallRFTunedMax, test_specificityRFTunedMax, auc(roc_testRFTunedMax)))

# Output dos resultados todos
print(results_RFTunedMax)

# Exportar results_RFTunedMaxing para Excel
write_xlsx(results_RFTunedMax, path = paste0(dir_path,"/RFTunedMax_results.xlsx"))


# ------------------------------
# BOOSTING METHOD - S/ TUNING
# ------------------------------
library(gbm)
library(pROC)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/Boosting"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_Boosting <- data.frame(Distribution = character(),
                               Train_Accuracy = numeric(),
                               Train_Precision = numeric(),
                               Train_Recall = numeric(),
                               Train_Specificity = numeric(),
                               Train_AUC = numeric(),
                               Test_Accuracy = numeric(),
                               Test_Precision = numeric(),
                               Test_Recall = numeric(),
                               Test_Specificity = numeric(),
                               Test_AUC = numeric(),
                               stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy", "Test_Precision",
               "Test_Recall", "Test_Specificity", "Test_AUC")

results_Boosting <- rbind(results_Boosting,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_boost_model <- function(learning_rate, n_trees, interaction_depth) {
    boost_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                       n.trees = n_trees, interaction.depth = interaction_depth,
                       shrinkage = learning_rate)
    train_probabilities <- predict(boost_model, newdata = train_data, n.trees = n_trees, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_boost_model <- function(learning_rate, n_trees, interaction_depth) {
    boost_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                       n.trees = n_trees, interaction.depth = interaction_depth,
                       shrinkage = learning_rate)
    test_probabilities <- predict(boost_model, newdata = test_data, n.trees = n_trees, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Treinar modelo final
  # --------------------------------------------------------
  final_train_boost_model <- gbm(Class ~ ., data = train_data, distribution = i_dist)
  final_test_boost_model <- gbm(Class ~ ., data = test_data, distribution = i_dist)
  
  # Parte 3: Avaliação do Boosting via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoost <- predict(final_train_boost_model, newdata = train_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  cat("Matriz de Contingência - Train Set (Boosting - ", i_dist, "):\n")
  train_conf_matrixBoost <- table(ifelse(train_predictionsBoost > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(train_conf_matrixBoost)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoost
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoost <- sum(diag(train_conf_matrixBoost)) / sum(train_conf_matrixBoost)
  train_precisionBoost <- train_conf_matrixBoost[2, 2] / sum(train_conf_matrixBoost[, 2])
  train_recallBoost <- train_conf_matrixBoost[2, 2] / sum(train_conf_matrixBoost[2, ])
  train_specificityBoost <- train_conf_matrixBoost[1, 1] / sum(train_conf_matrixBoost[1, ])
  
  cat("Acurácia - Train Set (Boosting - ", i_dist, "):", round(train_accuracyBoost, 2), "\n")
  cat("Precisão - Train Set (Boosting - ", i_dist, "):", round(train_precisionBoost, 2), "\n")
  cat("Sensibilidade - Train Set (Boosting - ", i_dist, "):", round(train_recallBoost, 2), "\n")
  cat("Especificidade - Train Set (Boosting - ", i_dist, "):", round(train_specificityBoost, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoost <- predict(final_test_boost_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  cat("Matriz de Contingência - Test Set (Boosting - ", i_dist, "):\n")
  test_conf_matrixBoost <- table(ifelse(test_predictionsBoost > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(test_conf_matrixBoost)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoost
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoost <- sum(diag(test_conf_matrixBoost)) / sum(test_conf_matrixBoost)
  test_precisionBoost <- test_conf_matrixBoost[2, 2] / sum(test_conf_matrixBoost[, 2])
  test_recallBoost <- test_conf_matrixBoost[2, 2] / sum(test_conf_matrixBoost[2, ])
  test_specificityBoost <- test_conf_matrixBoost[1, 1] / sum(test_conf_matrixBoost[1, ])
  
  cat("Acurácia - Test Set (Boosting - ", i_dist, "):", round(test_accuracyBoost, 2), "\n")
  cat("Precisão - Test Set (Boosting - ", i_dist, "):", round(test_precisionBoost, 2), "\n")
  cat("Sensibilidade - Test Set (Boosting - ", i_dist, "):", round(test_recallBoost, 2), "\n")
  cat("Especificidade - Test Set (Boosting - ", i_dist, "):", round(test_specificityBoost, 2), "\n")
  
  # Parte 4: Avaliação do Boosting via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  boosting_ROC_train <- file.path(dir_path, paste0("ROC_Train_Boosting_", i_dist, ".png"))
  boosting_ROC_test <- file.path(dir_path, paste0("ROC_Test_Boosting_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoost <- predict(final_train_boost_model, newdata = train_data, type = "response")
  
  # Criar a Curva ROC
  roc_trainBoost <- roc(train_data$Class, train_probabilitiesBoost, levels = c(0, 1))
  
  # Plot da Curva ROC
  png(file = boosting_ROC_train)
  plot(roc_trainBoost, main = cat("ROC Curve - Training Set (Boosting - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoost), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  cat("AUC - Training Set (Boosting - ", i_dist, " ):", auc(roc_trainBoost), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoost <- predict(final_test_boost_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoost <- roc(test_data$Class, test_probabilitiesBoost, levels = c(0, 1))
  
  # Plot da Curva ROC
  png(file = boosting_ROC_test)
  plot(roc_testBoost, main = cat("ROC Curve - Test Set (Boosting - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoost), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  cat("AUC - Test Set (Boosting - ", i_dist, " ):", auc(roc_testBoost), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_Boosting <- rbind(results_Boosting,
                            c(i_dist, train_accuracyBoost, train_precisionBoost, train_recallBoost, 
                              train_specificityBoost, auc(roc_trainBoost), test_accuracyBoost, test_precisionBoost,
                              test_recallBoost, test_specificityBoost, auc(roc_testBoost)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_Boosting)

library(writexl)
library(openxlsx)

# Exportar results_Boosting para Excel
write_xlsx(results_Boosting, path = paste0(dir_path,"/boosting_results.xlsx"))


# ------------------------------------
# BOOSTING METHOD - C/ TUNING [learnRate]
# ------------------------------------
library(gbm)
library(pROC)
library(writexl)
library(openxlsx)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned/learnRate"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTuned_learnRate <- data.frame(Distribution = character(),
                                              Train_learnRate = numeric(),
                                              Train_Accuracy = numeric(),
                                              Train_Precision = numeric(),
                                              Train_Recall = numeric(),
                                              Train_Specificity = numeric(),
                                              Train_AUC = numeric(),
                                              Test_learnRate = numeric(),
                                              Test_Accuracy = numeric(),
                                              Test_Precision = numeric(),
                                              Test_Recall = numeric(),
                                              Test_Specificity = numeric(),
                                              Test_AUC = numeric(),
                                              stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_learnRate", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_learnRate", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTuned_learnRate <- rbind(results_BoostingTuned_learnRate,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_BoostTuned_learnRate_model <- function(learning_rate) {
    BoostTuned_learnRate_model <- gbm(Class ~ ., data = train_data, distribution = i_dist, shrinkage = learning_rate)
    train_probabilities <- predict(BoostTuned_learnRate_model, newdata = train_data, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_BoostTuned_learnRate_model <- function(learning_rate) {
    BoostTuned_learnRate_model <- gbm(Class ~ ., data = test_data, distribution = i_dist, shrinkage = learning_rate)
    test_probabilities <- predict(BoostTuned_learnRate_model, newdata = test_data, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Encontrar melhores hiperparametros
  # ---------------------------------------
  # Definir candidatos
  learning_rate_values <- c(0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1) # Taxa de aprendizado
  #n_trees_values <- c(100, 150, 200, 250, 300, 350, 400, 450)  # Número de árvores
  #interaction_depth_values <- c(3, 4, 5, 6, 7)                               # Profundidade de interação
  
  # Armazenar resultados num quadro de dados
  train_results <- data.frame(
    learning_rate = numeric(),
    auc_value = numeric()
  )
  test_results <- data.frame(
    learning_rate = numeric(),
    auc_value = numeric()
  )
  
  # Encontrar hiperparâmetros ótimos através de Grid Search
  # Train Set
  best_train_BoostTuned_learnRate_auc <- 0
  best_train_BoostTuned_learnRate_params <- c()
  auc_value_list <- c()
  
  for (learning_rate in learning_rate_values) {
    auc_value <- train_BoostTuned_learnRate_model(learning_rate)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_train_BoostTuned_learnRate_auc) {
      best_train_BoostTuned_learnRate_auc <- auc_value
      best_train_BoostTuned_learnRate_params <- c(learning_rate = learning_rate)
    }
    
    # Armazenar os resultados
    train_results <- rbind(train_results, c(learning_rate, auc_value))
  }
  
  png(file = paste0(dir_path,"/Train_learnRate_Evaluation_",i_dist,".png"))
  plot(x=learning_rate_values, y=auc_value_list, xlab="learnRate", ylab="AUC Value", 
       main = paste0("learnRate Evaluation - Train Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_train_BoostTuned_learnRate_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_train_BoostTuned_learnRate_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(train_results) <- c('learning_rate', 'auc_value')
  print(train_results)
  
  # Test Set
  best_test_BoostTuned_learnRate_auc <- 0
  best_test_BoostTuned_learnRate_params <- c()
  auc_value_list <- c()
  
  for (learning_rate in learning_rate_values) {
    auc_value <- test_BoostTuned_learnRate_model(learning_rate)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_test_BoostTuned_learnRate_auc) {
      best_test_BoostTuned_learnRate_auc <- auc_value
      best_test_BoostTuned_learnRate_params <- c(learning_rate = learning_rate)
    }
    
    # Armazenar os resultados
    test_results <- rbind(test_results, c(learning_rate, auc_value))
  }
  
  png(file = paste0(dir_path,"/Test_learnRate_Evaluation_",i_dist,".png"))
  plot(x=learning_rate_values, y=auc_value_list, xlab="learnRate", ylab="AUC Value", 
       main = paste0("learnRate Evaluation - Test Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_test_BoostTuned_learnRate_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_test_BoostTuned_learnRate_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(test_results) <- c('learning_rate', 'auc_value')
  
  print(test_results)
  
  
  # Parte 3: Treinar modelo final com hiperparâmetros ótimos
  # --------------------------------------------------------
  final_train_BoostTuned_learnRate_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                                                shrinkage = best_train_BoostTuned_learnRate_params[["learning_rate"]])
  final_test_BoostTuned_learnRate_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                                               shrinkage = best_test_BoostTuned_learnRate_params[["learning_rate"]])
  
  # Parte 4: Avaliação do Boosting via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoostTuned_learnRate <- predict(final_train_BoostTuned_learnRate_model, newdata = train_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  train_conf_matrixBoostTuned_learnRate <- table(ifelse(train_predictionsBoostTuned_learnRate > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(paste0("Matriz de Contingência - Train Set (BoostingTuned_learnRate - ", i_dist, "):"))
  print(train_conf_matrixBoostTuned_learnRate)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTuned_learnRate
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTuned_learnRate <- sum(diag(train_conf_matrixBoostTuned_learnRate)) / sum(train_conf_matrixBoostTuned_learnRate)
  train_precisionBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[2, 2] / sum(train_conf_matrixBoostTuned_learnRate[, 2])
  train_recallBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[2, 2] / sum(train_conf_matrixBoostTuned_learnRate[2, ])
  train_specificityBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[1, 1] / sum(train_conf_matrixBoostTuned_learnRate[1, ])
  
  paste0("Acurácia - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_accuracyBoostTuned_learnRate, 2), "\n")
  paste0("Precisão - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_precisionBoostTuned_learnRate, 2), "\n")
  paste0("Sensibilidade - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_recallBoostTuned_learnRate, 2), "\n")
  paste0("Especificidade - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_specificityBoostTuned_learnRate, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTuned_learnRate <- predict(final_test_BoostTuned_learnRate_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTuned_learnRate <- table(ifelse(test_predictionsBoostTuned_learnRate > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(paste0("Matriz de Contingência - Test Set (BoostingTuned_learnRate - ", i_dist, "):"))
  print(test_conf_matrixBoostTuned_learnRate)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTuned_learnRate
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTuned_learnRate <- sum(diag(test_conf_matrixBoostTuned_learnRate)) / sum(test_conf_matrixBoostTuned_learnRate)
  test_precisionBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[2, 2] / sum(test_conf_matrixBoostTuned_learnRate[, 2])
  test_recallBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[2, 2] / sum(test_conf_matrixBoostTuned_learnRate[2, ])
  test_specificityBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[1, 1] / sum(test_conf_matrixBoostTuned_learnRate[1, ])
  
  paste0("Acurácia - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_accuracyBoostTuned_learnRate, 2), "\n")
  paste0("Precisão - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_precisionBoostTuned_learnRate, 2), "\n")
  paste0("Sensibilidade - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_recallBoostTuned_learnRate, 2), "\n")
  paste0("Especificidade - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_specificityBoostTuned_learnRate, 2), "\n")
  
  # Parte 5: Avaliação do Boosting via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  BoostingTuned_learnRate_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTuned_learnRate_", i_dist, ".png"))
  BoostingTuned_learnRate_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTuned_learnRate_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoostTuned_learnRate <- predict(final_train_BoostTuned_learnRate_model, newdata = train_data, type = "response")
  
  # Criar a Curva ROC
  roc_trainBoostTuned_learnRate <- roc(train_data$Class, train_probabilitiesBoostTuned_learnRate, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_learnRate_ROC_train)
  plot(roc_trainBoostTuned_learnRate, main = paste0("ROC Curve - Train Set (BoostingTuned_learnRate - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTuned_learnRate), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Train Set (BoostingTuned_learnRate - ", i_dist, "):", auc(roc_trainBoostTuned_learnRate), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTuned_learnRate <- predict(final_test_BoostTuned_learnRate_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTuned_learnRate <- roc(test_data$Class, test_probabilitiesBoostTuned_learnRate, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_learnRate_ROC_test)
  plot(roc_testBoostTuned_learnRate, main = paste0("ROC Curve - Test Set (BoostingTuned_learnRate - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTuned_learnRate), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Test Set (BoostingTuned_learnRate - ", i_dist, "):", auc(roc_testBoostTuned_learnRate), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_BoostingTuned_learnRate <- rbind(results_BoostingTuned_learnRate,
                                           c(i_dist, best_train_BoostTuned_learnRate_params[["learning_rate"]], train_accuracyBoostTuned_learnRate, 
                                             train_precisionBoostTuned_learnRate, train_recallBoostTuned_learnRate, train_specificityBoostTuned_learnRate,
                                             auc(roc_trainBoostTuned_learnRate), best_test_BoostTuned_learnRate_params[["learning_rate"]], 
                                             test_accuracyBoostTuned_learnRate, test_precisionBoostTuned_learnRate,
                                             test_recallBoostTuned_learnRate, test_specificityBoostTuned_learnRate, auc(roc_testBoostTuned_learnRate)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTuned_learnRate)

# Exportar results_Boosting para Excel
write_xlsx(results_BoostingTuned_learnRate, path = paste0(dir_path,"/BoostingTuned_learnRate_results.xlsx"))


# ------------------------------------
# BOOSTING METHOD - C/ TUNING [nTrees]
# ------------------------------------
library(gbm)
library(pROC)
library(writexl)
library(openxlsx)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned/nTrees"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTuned_nTrees <- data.frame(Distribution = character(),
                                           Train_nTrees = numeric(),
                                           Train_iterDepth = numeric(),
                                           Train_learnRate = numeric(),
                                           Train_Accuracy = numeric(),
                                           Train_Precision = numeric(),
                                           Train_Recall = numeric(),
                                           Train_Specificity = numeric(),
                                           Train_AUC = numeric(),
                                           Test_nTrees = numeric(),
                                           Test_Accuracy = numeric(),
                                           Test_Precision = numeric(),
                                           Test_Recall = numeric(),
                                           Test_Specificity = numeric(),
                                           Test_AUC = numeric(),
                                           stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_nTrees", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_nTrees", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTuned_nTrees <- rbind(results_BoostingTuned_nTrees,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_BoostTuned_nTrees_model <- function(n_trees) {
    BoostTuned_nTrees_model <- gbm(Class ~ ., data = train_data, distribution = i_dist, n.trees = n_trees)
    train_probabilities <- predict(BoostTuned_nTrees_model, newdata = train_data, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_BoostTuned_nTrees_model <- function(n_trees) {
    BoostTuned_nTrees_model <- gbm(Class ~ ., data = test_data, distribution = i_dist, n.trees = n_trees)
    test_probabilities <- predict(BoostTuned_nTrees_model, newdata = test_data, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Encontrar melhores hiperparametros
  # ---------------------------------------
  # Definir candidatos
  #learning_rate_values <- c(0.01, 0.025, 0.05, 0.075, 0.1)                   # Taxa de aprendizado
  n_trees_values <- c(100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400, 425, 450)  # Número de árvores
  #interaction_depth_values <- c(3, 4, 5, 6, 7)                               # Profundidade de interação
  
  # Armazenar resultados num quadro de dados
  train_results <- data.frame(
    n_trees = numeric(),
    auc_value = numeric()
  )
  test_results <- data.frame(
    n_trees = numeric(),
    auc_value = numeric()
  )
  
  # Encontrar hiperparâmetros ótimos através de Grid Search
  # Train Set
  best_train_BoostTuned_nTrees_auc <- 0
  best_train_BoostTuned_nTrees_params <- c()
  auc_value_list <- c()
  
  for (n_trees in n_trees_values) {
    auc_value <- train_BoostTuned_nTrees_model(n_trees)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_train_BoostTuned_nTrees_auc) {
      best_train_BoostTuned_nTrees_auc <- auc_value
      best_train_BoostTuned_nTrees_params <- c(n_trees = n_trees)
    }
    
    # Armazenar os resultados
    train_results <- rbind(train_results, c(n_trees, auc_value))
  }
  
  png(file = paste0(dir_path,"/Train_nTrees_Evaluation_",i_dist,".png"))
  plot(x=n_trees_values, y=auc_value_list, xlab="nTrees", ylab="AUC Value", 
       main = cat("nTrees Evaluation - Train Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  cat("Melhor AUC (Treino):", best_train_BoostTuned_nTrees_auc, "\n")
  cat("Melhores Parâmetros (Treino):", best_train_BoostTuned_nTrees_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(train_results) <- c('n_trees', 'auc_value')
  print(train_results)
  
  # Test Set
  best_test_BoostTuned_nTrees_auc <- 0
  best_test_BoostTuned_nTrees_params <- c()
  auc_value_list <- c()
  
  for (n_trees in n_trees_values) {
    auc_value <- test_BoostTuned_nTrees_model(n_trees)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_test_BoostTuned_nTrees_auc) {
      best_test_BoostTuned_nTrees_auc <- auc_value
      best_test_BoostTuned_nTrees_params <- c(n_trees = n_trees)
    }
    
    # Armazenar os resultados
    test_results <- rbind(test_results, c(n_trees, auc_value))
  }
  
  png(file = paste0(dir_path,"/Test_nTrees_Evaluation_",i_dist,".png"))
  plot(x=n_trees_values, y=auc_value_list, xlab="nTrees", ylab="AUC Value", 
       main = cat("nTrees Evaluation - Test Set (", i_dist, ")"), col = "red", pch = 16, type="l")
  dev.off()
  
  cat("Melhor AUC (Treino):", best_test_BoostTuned_nTrees_auc, "\n")
  cat("Melhores Parâmetros (Treino):", best_test_BoostTuned_nTrees_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(test_results) <- c('n_trees', 'auc_value')
  
  print(test_results)
  
  
  # Parte 3: Treinar modelo final com hiperparâmetros ótimos
  # --------------------------------------------------------
  final_train_BoostTuned_nTrees_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                                             n.trees = best_train_BoostTuned_nTrees_params[["n_trees"]])
  final_test_BoostTuned_nTrees_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                                            n.trees = best_test_BoostTuned_nTrees_params[["n_trees"]])
  
  # Parte 4: Avaliação do Boosting via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoostTuned_nTrees <- predict(final_train_BoostTuned_nTrees_model, newdata = train_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  train_conf_matrixBoostTuned_nTrees <- table(ifelse(train_predictionsBoostTuned_nTrees > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(cat("Matriz de Contingência - Train Set (BoostingTuned_nTrees - ", i_dist, "):"))
  print(train_conf_matrixBoostTuned_nTrees)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTuned_nTrees
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTuned_nTrees <- sum(diag(train_conf_matrixBoostTuned_nTrees)) / sum(train_conf_matrixBoostTuned_nTrees)
  train_precisionBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[2, 2] / sum(train_conf_matrixBoostTuned_nTrees[, 2])
  train_recallBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[2, 2] / sum(train_conf_matrixBoostTuned_nTrees[2, ])
  train_specificityBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[1, 1] / sum(train_conf_matrixBoostTuned_nTrees[1, ])
  
  cat("Acurácia - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_accuracyBoostTuned_nTrees, 2), "\n")
  cat("Precisão - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_precisionBoostTuned_nTrees, 2), "\n")
  cat("Sensibilidade - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_recallBoostTuned_nTrees, 2), "\n")
  cat("Especificidade - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_specificityBoostTuned_nTrees, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTuned_nTrees <- predict(final_test_BoostTuned_nTrees_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTuned_nTrees <- table(ifelse(test_predictionsBoostTuned_nTrees > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(cat("Matriz de Contingência - Test Set (BoostingTuned_nTrees - ", i_dist, "):"))
  print(test_conf_matrixBoostTuned_nTrees)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTuned_nTrees
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTuned_nTrees <- sum(diag(test_conf_matrixBoostTuned_nTrees)) / sum(test_conf_matrixBoostTuned_nTrees)
  test_precisionBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[2, 2] / sum(test_conf_matrixBoostTuned_nTrees[, 2])
  test_recallBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[2, 2] / sum(test_conf_matrixBoostTuned_nTrees[2, ])
  test_specificityBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[1, 1] / sum(test_conf_matrixBoostTuned_nTrees[1, ])
  
  cat("Acurácia - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_accuracyBoostTuned_nTrees, 2), "\n")
  cat("Precisão - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_precisionBoostTuned_nTrees, 2), "\n")
  cat("Sensibilidade - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_recallBoostTuned_nTrees, 2), "\n")
  cat("Especificidade - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_specificityBoostTuned_nTrees, 2), "\n")
  
  # Parte 5: Avaliação do Boosting via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  BoostingTuned_nTrees_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTuned_nTrees_", i_dist, ".png"))
  BoostingTuned_nTrees_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTuned_nTrees_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoostTuned_nTrees <- predict(final_train_BoostTuned_nTrees_model, newdata = train_data, type = "response")
  
  # Criar a Curva ROC
  roc_trainBoostTuned_nTrees <- roc(train_data$Class, train_probabilitiesBoostTuned_nTrees, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_nTrees_ROC_train)
  plot(roc_trainBoostTuned_nTrees, main = cat("ROC Curve - Train Set (BoostingTuned_nTrees - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTuned_nTrees), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  cat("AUC - Train Set (BoostingTuned_nTrees - ", i_dist, "):", auc(roc_trainBoostTuned_nTrees), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTuned_nTrees <- predict(final_test_BoostTuned_nTrees_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTuned_nTrees <- roc(test_data$Class, test_probabilitiesBoostTuned_nTrees, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_nTrees_ROC_test)
  plot(roc_testBoostTuned_nTrees, main = cat("ROC Curve - Test Set (BoostingTuned_nTrees - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTuned_nTrees), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  cat("AUC - Test Set (BoostingTuned_nTrees - ", i_dist, "):", auc(roc_testBoostTuned_nTrees), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_BoostingTuned_nTrees <- rbind(results_BoostingTuned_nTrees,
                                        c(i_dist, best_train_BoostTuned_nTrees_params[["n_trees"]], train_accuracyBoostTuned_nTrees, 
                                          train_precisionBoostTuned_nTrees, train_recallBoostTuned_nTrees, train_specificityBoostTuned_nTrees,
                                          auc(roc_trainBoostTuned_nTrees), best_test_BoostTuned_nTrees_params[["n_trees"]], 
                                          test_accuracyBoostTuned_nTrees, test_precisionBoostTuned_nTrees,
                                          test_recallBoostTuned_nTrees, test_specificityBoostTuned_nTrees, auc(roc_testBoostTuned_nTrees)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTuned_nTrees)

# Exportar results_Boosting para Excel
write_xlsx(results_BoostingTuned_nTrees, path = paste0(dir_path,"/BoostingTuned_nTrees_results.xlsx"))


# ------------------------------------
# BOOSTING METHOD - C/ TUNING [interDepth]
# ------------------------------------
library(gbm)
library(pROC)
library(writexl)
library(openxlsx)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned/interDepth"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTuned_interDepth <- data.frame(Distribution = character(),
                                               Train_interDepth = numeric(),
                                               Train_Accuracy = numeric(),
                                               Train_Precision = numeric(),
                                               Train_Recall = numeric(),
                                               Train_Specificity = numeric(),
                                               Train_AUC = numeric(),
                                               Test_interDepth = numeric(),
                                               Test_Accuracy = numeric(),
                                               Test_Precision = numeric(),
                                               Test_Recall = numeric(),
                                               Test_Specificity = numeric(),
                                               Test_AUC = numeric(),
                                               stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_interDepth", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_interDepth", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTuned_interDepth <- rbind(results_BoostingTuned_interDepth,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_BoostTuned_interDepth_model <- function(interaction_depth) {
    BoostTuned_interDepth_model <- gbm(Class ~ ., data = train_data, distribution = i_dist, interaction.depth = interaction_depth)
    train_probabilities <- predict(BoostTuned_interDepth_model, newdata = train_data, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_BoostTuned_interDepth_model <- function(interaction_depth) {
    BoostTuned_interDepth_model <- gbm(Class ~ ., data = test_data, distribution = i_dist, interaction.depth = interaction_depth)
    test_probabilities <- predict(BoostTuned_interDepth_model, newdata = test_data, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Encontrar melhores hiperparametros
  # ---------------------------------------
  # Definir candidatos
  #learning_rate_values <- c(0.01, 0.025, 0.05, 0.075, 0.1)     # Taxa de aprendizado
  #n_trees_values <- c(100, 150, 200, 250, 300, 350, 400, 450)  # Número de árvores
  interaction_depth_values <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)  # Profundidade de interação
  
  # Armazenar resultados num quadro de dados
  train_results <- data.frame(
    interaction_depth = numeric(),
    auc_value = numeric()
  )
  test_results <- data.frame(
    interaction_depth = numeric(),
    auc_value = numeric()
  )
  
  # Encontrar hiperparâmetros ótimos através de Grid Search
  # Train Set
  best_train_BoostTuned_interDepth_auc <- 0
  best_train_BoostTuned_interDepth_params <- c()
  auc_value_list <- c()
  
  for (interaction_depth in interaction_depth_values) {
    auc_value <- train_BoostTuned_interDepth_model(interaction_depth)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_train_BoostTuned_interDepth_auc) {
      best_train_BoostTuned_interDepth_auc <- auc_value
      best_train_BoostTuned_interDepth_params <- c(interaction_depth = interaction_depth)
    }
    
    # Armazenar os resultados
    train_results <- rbind(train_results, c(interaction_depth, auc_value))
  }
  
  png(file = paste0(dir_path,"/Train_interDepth_Evaluation_",i_dist,".png"))
  plot(x=interaction_depth_values, y=auc_value_list, xlab="interDepth", ylab="AUC Value", 
       main = paste0("interDepth Evaluation - Train Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_train_BoostTuned_interDepth_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_train_BoostTuned_interDepth_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(train_results) <- c('interaction_depth', 'auc_value')
  print(train_results)
  
  # Test Set
  best_test_BoostTuned_interDepth_auc <- 0
  best_test_BoostTuned_interDepth_params <- c()
  auc_value_list <- c()
  
  for (interaction_depth in interaction_depth_values) {
    auc_value <- test_BoostTuned_interDepth_model(interaction_depth)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_test_BoostTuned_interDepth_auc) {
      best_test_BoostTuned_interDepth_auc <- auc_value
      best_test_BoostTuned_interDepth_params <- c(interaction_depth = interaction_depth)
    }
    
    # Armazenar os resultados
    test_results <- rbind(test_results, c(interaction_depth, auc_value))
  }
  
  png(file = paste0(dir_path,"/Test_interDepth_Evaluation_",i_dist,".png"))
  plot(x=interaction_depth_values, y=auc_value_list, xlab="interDepth", ylab="AUC Value", 
       main = paste0("interDepth Evaluation - Test Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_test_BoostTuned_interDepth_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_test_BoostTuned_interDepth_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(test_results) <- c('interaction_depth', 'auc_value')
  
  print(test_results)
  
  
  # Parte 3: Treinar modelo final com hiperparâmetros ótimos
  # --------------------------------------------------------
  final_train_BoostTuned_interDepth_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                                                 interaction.depth = best_train_BoostTuned_interDepth_params[["interaction_depth"]])
  final_test_BoostTuned_interDepth_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                                                interaction.depth = best_test_BoostTuned_interDepth_params[["interaction_depth"]])
  
  # Parte 4: Avaliação do Boosting via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoostTuned_interDepth <- predict(final_train_BoostTuned_interDepth_model, newdata = train_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  train_conf_matrixBoostTuned_interDepth <- table(ifelse(train_predictionsBoostTuned_interDepth > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(paste0("Matriz de Contingência - Train Set (BoostingTuned_interDepth - ", i_dist, "):"))
  print(train_conf_matrixBoostTuned_interDepth)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTuned_interDepth
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTuned_interDepth <- sum(diag(train_conf_matrixBoostTuned_interDepth)) / sum(train_conf_matrixBoostTuned_interDepth)
  train_precisionBoostTuned_interDepth <- train_conf_matrixBoostTuned_interDepth[2, 2] / sum(train_conf_matrixBoostTuned_interDepth[, 2])
  train_recallBoostTuned_interDepth <- train_conf_matrixBoostTuned_interDepth[2, 2] / sum(train_conf_matrixBoostTuned_interDepth[2, ])
  train_specificityBoostTuned_interDepth <- train_conf_matrixBoostTuned_interDepth[1, 1] / sum(train_conf_matrixBoostTuned_interDepth[1, ])
  
  paste0("Acurácia - Train Set (BoostingTuned_interDepth - ", i_dist, "):", round(train_accuracyBoostTuned_interDepth, 2), "\n")
  paste0("Precisão - Train Set (BoostingTuned_interDepth - ", i_dist, "):", round(train_precisionBoostTuned_interDepth, 2), "\n")
  paste0("Sensibilidade - Train Set (BoostingTuned_interDepth - ", i_dist, "):", round(train_recallBoostTuned_interDepth, 2), "\n")
  paste0("Especificidade - Train Set (BoostingTuned_interDepth - ", i_dist, "):", round(train_specificityBoostTuned_interDepth, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTuned_interDepth <- predict(final_test_BoostTuned_interDepth_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTuned_interDepth <- table(ifelse(test_predictionsBoostTuned_interDepth > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(paste0("Matriz de Contingência - Test Set (BoostingTuned_interDepth - ", i_dist, "):"))
  print(test_conf_matrixBoostTuned_interDepth)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTuned_interDepth
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTuned_interDepth <- sum(diag(test_conf_matrixBoostTuned_interDepth)) / sum(test_conf_matrixBoostTuned_interDepth)
  test_precisionBoostTuned_interDepth <- test_conf_matrixBoostTuned_interDepth[2, 2] / sum(test_conf_matrixBoostTuned_interDepth[, 2])
  test_recallBoostTuned_interDepth <- test_conf_matrixBoostTuned_interDepth[2, 2] / sum(test_conf_matrixBoostTuned_interDepth[2, ])
  test_specificityBoostTuned_interDepth <- test_conf_matrixBoostTuned_interDepth[1, 1] / sum(test_conf_matrixBoostTuned_interDepth[1, ])
  
  paste0("Acurácia - Test Set (BoostingTuned_interDepth - ", i_dist, "):", round(test_accuracyBoostTuned_interDepth, 2), "\n")
  paste0("Precisão - Test Set (BoostingTuned_interDepth - ", i_dist, "):", round(test_precisionBoostTuned_interDepth, 2), "\n")
  paste0("Sensibilidade - Test Set (BoostingTuned_interDepth - ", i_dist, "):", round(test_recallBoostTuned_interDepth, 2), "\n")
  paste0("Especificidade - Test Set (BoostingTuned_interDepth - ", i_dist, "):", round(test_specificityBoostTuned_interDepth, 2), "\n")
  
  # Parte 5: Avaliação do Boosting via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  BoostingTuned_interDepth_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTuned_interDepth_", i_dist, ".png"))
  BoostingTuned_interDepth_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTuned_interDepth_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoostTuned_interDepth <- predict(final_train_BoostTuned_interDepth_model, newdata = train_data, type = "response")
  
  # Criar a Curva ROC
  roc_trainBoostTuned_interDepth <- roc(train_data$Class, train_probabilitiesBoostTuned_interDepth, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_interDepth_ROC_train)
  plot(roc_trainBoostTuned_interDepth, main = paste0("ROC Curve - Train Set (BoostingTuned_interDepth - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTuned_interDepth), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Train Set (BoostingTuned_interDepth - ", i_dist, "):", auc(roc_trainBoostTuned_interDepth), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTuned_interDepth <- predict(final_test_BoostTuned_interDepth_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTuned_interDepth <- roc(test_data$Class, test_probabilitiesBoostTuned_interDepth, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_interDepth_ROC_test)
  plot(roc_testBoostTuned_interDepth, main = paste0("ROC Curve - Test Set (BoostingTuned_interDepth - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTuned_interDepth), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Test Set (BoostingTuned_interDepth - ", i_dist, "):", auc(roc_testBoostTuned_interDepth), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_BoostingTuned_interDepth <- rbind(results_BoostingTuned_interDepth,
                                            c(i_dist, best_train_BoostTuned_interDepth_params[["interaction_depth"]], train_accuracyBoostTuned_interDepth, 
                                              train_precisionBoostTuned_interDepth, train_recallBoostTuned_interDepth, train_specificityBoostTuned_interDepth,
                                              auc(roc_trainBoostTuned_interDepth), best_test_BoostTuned_interDepth_params[["interaction_depth"]], 
                                              test_accuracyBoostTuned_interDepth, test_precisionBoostTuned_interDepth,
                                              test_recallBoostTuned_interDepth, test_specificityBoostTuned_interDepth, auc(roc_testBoostTuned_interDepth)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTuned_interDepth)

# Exportar results_Boosting para Excel
write_xlsx(results_BoostingTuned_interDepth, path = paste0(dir_path,"/BoostingTuned_interDepth_results.xlsx"))


# ----------------------------------
# BOOSTING METHOD - C/ TUNING TRIPLO
# ----------------------------------
library(gbm)
library(pROC)
library(writexl)
library(openxlsx)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned/BoostingTunedMax"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTunedMax <- data.frame(Distribution = character(),
                                       Train_nTrees = numeric(),
                                       Train_interDepth = numeric(),
                                       Train_learnRate = numeric(),
                                       Train_Accuracy = numeric(),
                                       Train_Precision = numeric(),
                                       Train_Recall = numeric(),
                                       Train_Specificity = numeric(),
                                       Train_AUC = numeric(),
                                       Test_nTrees = numeric(),
                                       Test_interDepth = numeric(),
                                       Test_learnRate = numeric(),
                                       Test_Accuracy = numeric(),
                                       Test_Precision = numeric(),
                                       Test_Recall = numeric(),
                                       Test_Specificity = numeric(),
                                       Test_AUC = numeric(),
                                       stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_nTrees", "Train_interDepth", "Train_learnRate",
               "Train_Accuracy", "Train_Precision", "Train_Recall", "Train_Specificity",
               "Train_AUC", "Test_nTrees", "Test_interDepth", "Test_LearnRate", "Test_Accuracy", 
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTunedMax <- rbind(results_BoostingTunedMax,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_BoostTunedMax_model <- function(learning_rate, n_trees, interaction_depth) {
    BoostTunedMax_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                               n.trees = n_trees, interaction.depth = interaction_depth,
                               shrinkage = learning_rate)
    train_probabilities <- predict(BoostTunedMax_model, newdata = train_data, n.trees = n_trees, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_BoostTunedMax_model <- function(learning_rate, n_trees, interaction_depth) {
    BoostTunedMax_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                               n.trees = n_trees, interaction.depth = interaction_depth,
                               shrinkage = learning_rate)
    test_probabilities <- predict(BoostTunedMax_model, newdata = test_data, n.trees = n_trees, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Encontrar melhores hiperparametros
  # ---------------------------------------
  # Definir candidatos
  learning_rate_values <- c(0.01, 0.025, 0.05, 0.075, 0.1)  # Taxa de aprendizado
  n_trees_values <- c(150, 200, 250, 300, 350)            # Número de árvores
  interaction_depth_values <- c(3, 4, 5, 6, 7)       # Profundidade de interação
  
  # Armazenar resultados num quadro de dados
  train_results <- data.frame(
    learning_rate = numeric(),
    n_trees = numeric(),
    interaction_depth = numeric(),
    auc_value = numeric()
  )
  test_results <- data.frame(
    learning_rate = numeric(),
    n_trees = numeric(),
    interaction_depth = numeric(),
    auc_value = numeric()
  )
  
  # Encontrar hiperparâmetros ótimos através de Grid Search
  # Train Set
  best_train_BoostTunedMax_auc <- 0
  best_train_BoostTunedMax_params <- c()
  
  for (learning_rate in learning_rate_values) {
    for (n_trees in n_trees_values) {
      for (interaction_depth in interaction_depth_values) {
        auc_value <- train_BoostTunedMax_model(learning_rate, n_trees, interaction_depth)
        
        if (auc_value > best_train_BoostTunedMax_auc) {
          best_train_BoostTunedMax_auc <- auc_value
          best_train_BoostTunedMax_params <- c(learning_rate = learning_rate, n_trees = n_trees, interaction_depth = interaction_depth)
        }
        
        # Armazenar os resultados
        train_results <- rbind(train_results, c(learning_rate, n_trees, interaction_depth, auc_value))
      }
    }
  }
  
  paste0("Melhor AUC (Treino):", best_train_BoostTunedMax_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_train_BoostTunedMax_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(train_results) <- c('learning_rate', 'n_trees', 'interaction_depth', 'auc_value')
  
  print(train_results)
  
  # Test Set
  # Encontrar hiperparâmetros ótimos através de Grid Search
  best_test_BoostTunedMax_auc <- 0
  best_test_BoostTunedMax_params <- c()
  
  for (learning_rate in learning_rate_values) {
    for (n_trees in n_trees_values) {
      for (interaction_depth in interaction_depth_values) {
        auc_value <- test_BoostTunedMax_model(learning_rate, n_trees, interaction_depth)
        
        if (auc_value > best_test_BoostTunedMax_auc) {
          best_test_BoostTunedMax_auc <- auc_value
          best_test_BoostTunedMax_params <- c(learning_rate = learning_rate, n_trees = n_trees, interaction_depth = interaction_depth)
        }
        
        # Armazenar os resultados
        test_results <- rbind(test_results, c(learning_rate, n_trees, interaction_depth, auc_value))
      }
    }
  }
  
  paste0("Melhor AUC (Teste):", best_test_BoostTunedMax_auc, "\n")
  paste0("Melhores Parâmetros (Teste):", best_test_BoostTunedMax_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(test_results) <- c('learning_rate', 'n_trees', 'interaction_depth', 'auc_value')
  
  print(test_results)
  
  
  # Parte 3: Treinar modelo final com hiperparâmetros ótimos
  # --------------------------------------------------------
  final_train_BoostTunedMax_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                                         n.trees = best_train_BoostTunedMax_params[["n_trees"]],
                                         interaction.depth = best_train_BoostTunedMax_params[["interaction_depth"]],
                                         shrinkage = best_train_BoostTunedMax_params[["learning_rate"]])
  final_test_BoostTunedMax_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                                        n.trees = best_test_BoostTunedMax_params[["n_trees"]],
                                        interaction.depth = best_test_BoostTunedMax_params[["interaction_depth"]],
                                        shrinkage = best_test_BoostTunedMax_params[["learning_rate"]])
  
  # Parte 4: Avaliação do BoostTunedMaxing via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoostTunedMax <- predict(final_train_BoostTunedMax_model, newdata = train_data, n.trees = best_train_BoostTunedMax_params[["n_trees"]], type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  train_conf_matrixBoostTunedMax <- table(ifelse(train_predictionsBoostTunedMax > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(paste0("Matriz de Contingência - Train Set (BoostingTunedMax - ", i_dist, "):"))
  print(train_conf_matrixBoostTunedMax)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTunedMax
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTunedMax <- sum(diag(train_conf_matrixBoostTunedMax)) / sum(train_conf_matrixBoostTunedMax)
  train_precisionBoostTunedMax <- train_conf_matrixBoostTunedMax[2, 2] / sum(train_conf_matrixBoostTunedMax[, 2])
  train_recallBoostTunedMax <- train_conf_matrixBoostTunedMax[2, 2] / sum(train_conf_matrixBoostTunedMax[2, ])
  train_specificityBoostTunedMax <- train_conf_matrixBoostTunedMax[1, 1] / sum(train_conf_matrixBoostTunedMax[1, ])
  
  paste0("Acurácia - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_accuracyBoostTunedMax, 2), "\n")
  paste0("Precisão - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_precisionBoostTunedMax, 2), "\n")
  paste0("Sensibilidade - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_recallBoostTunedMax, 2), "\n")
  paste0("Especificidade - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_specificityBoostTunedMax, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTunedMax <- predict(final_test_BoostTunedMax_model, newdata = test_data, n.trees = best_test_BoostTunedMax_params[["n_trees"]], type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTunedMax <- table(ifelse(test_predictionsBoostTunedMax > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(paste0("Matriz de Contingência - Test Set (BoostingTunedMax - ", i_dist, "):"))
  print(test_conf_matrixBoostTunedMax)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTunedMax
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTunedMax <- sum(diag(test_conf_matrixBoostTunedMax)) / sum(test_conf_matrixBoostTunedMax)
  test_precisionBoostTunedMax <- test_conf_matrixBoostTunedMax[2, 2] / sum(test_conf_matrixBoostTunedMax[, 2])
  test_recallBoostTunedMax <- test_conf_matrixBoostTunedMax[2, 2] / sum(test_conf_matrixBoostTunedMax[2, ])
  test_specificityBoostTunedMax <- test_conf_matrixBoostTunedMax[1, 1] / sum(test_conf_matrixBoostTunedMax[1, ])
  
  paste0("Acurácia - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_accuracyBoostTunedMax, 2), "\n")
  paste0("Precisão - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_precisionBoostTunedMax, 2), "\n")
  paste0("Sensibilidade - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_recallBoostTunedMax, 2), "\n")
  paste0("Especificidade - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_specificityBoostTunedMax, 2), "\n")
  
  # Parte 5: Avaliação do BoostTunedMaxing via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  BoostingTunedMax_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTunedMax_", i_dist, ".png"))
  BoostingTunedMax_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTunedMax_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoostTunedMax <- predict(final_train_BoostTunedMax_model, newdata = train_data, n.trees = best_train_BoostTunedMax_params[["n_trees"]], type = "response")
  
  # Criar a Curva ROC
  roc_trainBoostTunedMax <- roc(train_data$Class, train_probabilitiesBoostTunedMax, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTunedMax_ROC_train)
  plot(roc_trainBoostTunedMax, main = paste0("ROC Curve - Train Set (BoostingTunedMax - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTunedMax), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Train Set (BoostingTunedMax - ", i_dist, "):", auc(roc_trainBoostTunedMax), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTunedMax <- predict(final_test_BoostTunedMax_model, newdata = test_data, n.trees = best_test_BoostTunedMax_params[["n_trees"]], type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTunedMax <- roc(test_data$Class, test_probabilitiesBoostTunedMax, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTunedMax_ROC_test)
  plot(roc_testBoostTunedMax, main = paste0("ROC Curve - Test Set (BoostingTunedMax - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTunedMax), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Test Set (BoostingTunedMax - ", i_dist, "):", auc(roc_testBoostTunedMax), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_BoostingTunedMax <- rbind(results_BoostingTunedMax,
                                    c(i_dist, best_train_BoostTunedMax_params[["n_trees"]], best_train_BoostTunedMax_params[["interaction_depth"]],
                                      best_train_BoostTunedMax_params[["learning_rate"]], train_accuracyBoostTunedMax, train_precisionBoostTunedMax, 
                                      train_recallBoostTunedMax, train_specificityBoostTunedMax, auc(roc_trainBoostTunedMax),
                                      best_test_BoostTunedMax_params[["n_trees"]], best_test_BoostTunedMax_params[["interaction_depth"]],
                                      best_test_BoostTunedMax_params[["learning_rate"]], test_accuracyBoostTunedMax, test_precisionBoostTunedMax,
                                      test_recallBoostTunedMax, test_specificityBoostTunedMax, auc(roc_testBoostTunedMax)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTunedMax)

# Exportar results_BoostTunedMaxing para Excel
write_xlsx(results_BoostingTunedMax, path = paste0(dir_path,"/BoostingTunedMax_results.xlsx"))


# --------------------------------
# SUPPORT VECTOR MACHINES (SVM)
# --------------------------------
library(e1071)
library(ggplot2)

# Parte 1: Tratamento dos dados
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots para SVM
dir_path_SVM <- "Images/SVM"

if (!file.exists(dir_path_SVM)) {
  dir.create(dir_path_SVM, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros para SVM
results_SVM <- data.frame(Kernel = character(),
                          Num_Support_Vectors = numeric(),
                          Train_Accuracy = numeric(),
                          Train_Precision = numeric(),
                          Train_Recall = numeric(),
                          Train_Specificity = numeric(),
                          Test_Accuracy = numeric(),
                          Test_Precision = numeric(),
                          Test_Recall = numeric(),
                          Test_Specificity = numeric(),
                          stringsAsFactors = FALSE)

varsNames_SVM <- c("Kernel", "Num_Support_Vectors", "Train_Accuracy", "Train_Precision", "Train_Recall",
                   "Train_Specificity", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_Specificity")

results_SVM <- rbind(results_SVM, varsNames_SVM)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

# Parte 2: Treinamento e Avaliação do SVM com Radial, Linear, e Sigmoid Kernels
# ---------------------------------------
# Função para treinar e avaliar o SVM
train_and_evaluate_SVM <- function(kernel_type, train_data, test_data) {
  # Extrair os nomes das features
  feature_names <- colnames(train_data[, 1:(ncol(train_data) - 1)])
  
  # Criar a fórmula para SVM
  SVM_formula <- as.formula(paste("Class ~", paste(feature_names, collapse = " + ")))
  
  # Treinar modelo SVM
  SVM_model <- svm(SVM_formula, data = train_data, kernel = kernel_type)
  
  # Previsões para o dataset de treino
  train_predictions_SVM <- predict(SVM_model, newdata = train_data)
  
  # Matriz de contigência para o dataset de treino
  train_conf_matrix_SVM <- table(train_predictions_SVM, train_data$Class)
  print(paste("Matriz de Contingencia - Train Set (SVM - ", kernel_type, "kernel):"))
  print(train_conf_matrix_SVM)
  
  arrayTrainConfMats[[kernel_type]] <<- train_conf_matrix_SVM
  
  # Métricas de performance para o dataset de treino
  train_accuracy_SVM <- sum(diag(train_conf_matrix_SVM)) / sum(train_conf_matrix_SVM)
  train_precision_SVM <- train_conf_matrix_SVM[2, 2] / sum(train_conf_matrix_SVM[, 2])
  train_recall_SVM <- train_conf_matrix_SVM[2, 2] / sum(train_conf_matrix_SVM[2, ])
  train_specificity_SVM <- train_conf_matrix_SVM[1, 1] / sum(train_conf_matrix_SVM[1, ])
  
  paste0("Acuracia - Train Set (SVM -", kernel_type, "kernel):", round(train_accuracy_SVM, 2), "\n")
  paste0("Precisao - Train Set (SVM -", kernel_type, "kernel):", round(train_precision_SVM, 2), "\n")
  paste0("Sensitividade - Train Set (SVM -", kernel_type, "kernel):", round(train_recall_SVM, 2), "\n")
  paste0("Especificidade - Train Set (SVM -", kernel_type, "kernel):", round(train_specificity_SVM, 2), "\n")
  
  # Previsões para o dataset de teste
  test_predictions_SVM <- predict(SVM_model, newdata = test_data)
  
  # Matriz de contigência para o dataset de teste
  test_conf_matrix_SVM <- table(test_predictions_SVM, test_data$Class)
  print(paste("Matriz de Contingencia - Test Set (SVM -", kernel_type, "kernel):"))
  print(test_conf_matrix_SVM)
  
  arrayTestConfMats[[kernel_type]] <<- test_conf_matrix_SVM
  
  # Métricas de performance para o dataset de teste
  test_accuracy_SVM <- sum(diag(test_conf_matrix_SVM)) / sum(test_conf_matrix_SVM)
  test_precision_SVM <- test_conf_matrix_SVM[2, 2] / sum(test_conf_matrix_SVM[, 2])
  test_recall_SVM <- test_conf_matrix_SVM[2, 2] / sum(test_conf_matrix_SVM[2, ])
  test_specificity_SVM <- test_conf_matrix_SVM[1, 1] / sum(test_conf_matrix_SVM[1, ])
  
  paste0("Acuracia - Test Set (SVM -", kernel_type, "kernel):", round(test_accuracy_SVM, 2), "\n")
  paste0("Precisao - Test Set (SVM -", kernel_type, "kernel):", round(test_precision_SVM, 2), "\n")
  paste0("Sensitividade - Test Set (SVM -", kernel_type, "kernel):", round(test_recall_SVM, 2), "\n")
  paste0("Especificidade - Test Set (SVM -", kernel_type, "kernel):", round(test_specificity_SVM, 2), "\n")
  
  # Criar Plot de Coordenadas Multidimensionais (Mega-Colagem de Plots)
  pdf(file.path(dir_path_SVM, paste0("SVM_", kernel_type, "_Plot.pdf")))
  
  # Gerar modelo separando os TP/FP/FN/TN; Multi-Plot
  pairs(train_data[, 1:8], 
        col = ifelse(train_data$Class == "Besni", "blue", "red"),      # TP&FP vs FN&TN
        pch = ifelse(train_data$Class == train_predictions_SVM, 1, 3)) # TP&TN vs FP&FN            
  
  # True Positive (Besni classificado com Besni)       -> Bola Azul
  # False Negative (Kecimen classificado como Besni)   -> Cruz Vermelha      TP | FP
  # False Positive (Besni classificado como Kecimen)   -> Cruz Azul         ---------
  # True Negative (Kecimen classificado como Kecimen)  -> Bola Vermelha      FN | TN
  
  dev.off()
  
  # Criar pasta para separar plots de comparações entre features (modelos)
  dir_path_sec_SVM <- paste0("Images/SVM/",kernel_type)
  
  if (!file.exists(dir_path_sec_SVM)) {
    dir.create(dir_path_sec_SVM, showWarnings = FALSE)
  }
  
  # Criacao de plots de comparacao feature vs feature individuais
  for(i in 1:8){
    for(j in 1:8){
      if(i<j){
        xAxis = colnames(train_data)[i]
        yAxis = colnames(train_data)[j]
        feature_duel = paste0(xAxis, "_vs_", yAxis)
        
        # Criar Plot de Coordenadas Multidimensionais (Feature vs Feature)
        png(file.path(dir_path_sec_SVM, paste0("SVM_", feature_duel, "_", kernel_type, "_Plot.png")))
        
        # Gerar modelo separando os TP/FP/FN/TN
        plot(x=train_data[,i], y=train_data[,j], 
             col = ifelse(train_data$Class == "Besni", "blue", "red"),       # TP&FP vs FN&TN
             pch = ifelse(train_data$Class == train_predictions_SVM, 1, 3),  # TP&TN vs FP&FN
             xlab = xAxis, ylab = yAxis, main = feature_duel)
        
        dev.off()
      }
    }
  }
  
  # Número de Vetores de Suporte
  paste0("Número de Vetores de Suporte: ", SVM_model$tot.nSV, "\n")
  
  # Output do sumário do modelo
  print(summary(SVM_model))
  
  # Agregar bolo dos dados calculados para o retornar
  results <- c(kernel_type, SVM_model$tot.nSV, train_accuracy_SVM, train_precision_SVM, 
               train_recall_SVM, train_specificity_SVM, test_accuracy_SVM, test_precision_SVM,
               test_recall_SVM, test_specificity_SVM)
  print(results)
  return(results)
}

# Radial Kernel
SVM_model_radial <- svm(Class ~ ., data = train_data, kernel = "radial")
results_SVM_radial <- train_and_evaluate_SVM("radial", train_data, test_data)
results_SVM <- rbind(results_SVM, results_SVM_radial)

# Linear Kernel
SVM_model_linear <- svm(Class ~ ., data = train_data, kernel = "linear")
results_SVM_linear <- train_and_evaluate_SVM("linear", train_data, test_data)
results_SVM <- rbind(results_SVM, results_SVM_linear)

# Sigmoid Kernel
SVM_model_sigmoid <- svm(Class ~ ., data = train_data, kernel = "sigmoid")
results_SVM_sigmoid <- train_and_evaluate_SVM("sigmoid", train_data, test_data)
results_SVM <- rbind(results_SVM, results_SVM_sigmoid)

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_SVM)

# Exportar results_SVM para Excel
write_xlsx(results_SVM, path = file.path(dir_path_SVM, "SVM_results.xlsx"))

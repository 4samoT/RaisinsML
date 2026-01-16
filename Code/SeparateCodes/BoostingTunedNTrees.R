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
       main = paste0("nTrees Evaluation - Train Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_train_BoostTuned_nTrees_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_train_BoostTuned_nTrees_params, "\n")
  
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
       main = paste0("nTrees Evaluation - Test Set (", i_dist, ")"), col = "red", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_test_BoostTuned_nTrees_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_test_BoostTuned_nTrees_params, "\n")
  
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
  print(paste0("Matriz de Contingência - Train Set (BoostingTuned_nTrees - ", i_dist, "):"))
  print(train_conf_matrixBoostTuned_nTrees)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTuned_nTrees
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTuned_nTrees <- sum(diag(train_conf_matrixBoostTuned_nTrees)) / sum(train_conf_matrixBoostTuned_nTrees)
  train_precisionBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[2, 2] / sum(train_conf_matrixBoostTuned_nTrees[, 2])
  train_recallBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[2, 2] / sum(train_conf_matrixBoostTuned_nTrees[2, ])
  train_specificityBoostTuned_nTrees <- train_conf_matrixBoostTuned_nTrees[1, 1] / sum(train_conf_matrixBoostTuned_nTrees[1, ])
  
  paste0("Acurácia - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_accuracyBoostTuned_nTrees, 2), "\n")
  paste0("Precisão - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_precisionBoostTuned_nTrees, 2), "\n")
  paste0("Sensibilidade - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_recallBoostTuned_nTrees, 2), "\n")
  paste0("Especificidade - Train Set (BoostingTuned_nTrees - ", i_dist, "):", round(train_specificityBoostTuned_nTrees, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTuned_nTrees <- predict(final_test_BoostTuned_nTrees_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTuned_nTrees <- table(ifelse(test_predictionsBoostTuned_nTrees > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(paste0("Matriz de Contingência - Test Set (BoostingTuned_nTrees - ", i_dist, "):"))
  print(test_conf_matrixBoostTuned_nTrees)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTuned_nTrees
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTuned_nTrees <- sum(diag(test_conf_matrixBoostTuned_nTrees)) / sum(test_conf_matrixBoostTuned_nTrees)
  test_precisionBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[2, 2] / sum(test_conf_matrixBoostTuned_nTrees[, 2])
  test_recallBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[2, 2] / sum(test_conf_matrixBoostTuned_nTrees[2, ])
  test_specificityBoostTuned_nTrees <- test_conf_matrixBoostTuned_nTrees[1, 1] / sum(test_conf_matrixBoostTuned_nTrees[1, ])
  
  paste0("Acurácia - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_accuracyBoostTuned_nTrees, 2), "\n")
  paste0("Precisão - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_precisionBoostTuned_nTrees, 2), "\n")
  paste0("Sensibilidade - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_recallBoostTuned_nTrees, 2), "\n")
  paste0("Especificidade - Test Set (BoostingTuned_nTrees - ", i_dist, "):", round(test_specificityBoostTuned_nTrees, 2), "\n")
  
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
  plot(roc_trainBoostTuned_nTrees, main = paste0("ROC Curve - Train Set (BoostingTuned_nTrees - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTuned_nTrees), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Train Set (BoostingTuned_nTrees - ", i_dist, "):", auc(roc_trainBoostTuned_nTrees), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTuned_nTrees <- predict(final_test_BoostTuned_nTrees_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTuned_nTrees <- roc(test_data$Class, test_probabilitiesBoostTuned_nTrees, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_nTrees_ROC_test)
  plot(roc_testBoostTuned_nTrees, main = paste0("ROC Curve - Test Set (BoostingTuned_nTrees - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTuned_nTrees), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Test Set (BoostingTuned_nTrees - ", i_dist, "):", auc(roc_testBoostTuned_nTrees), "\n")
  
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


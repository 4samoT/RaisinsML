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


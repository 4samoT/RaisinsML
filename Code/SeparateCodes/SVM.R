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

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

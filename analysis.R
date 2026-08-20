# Credit card fraud detection in R (KNN k=3/7, Naive Bayes, logistic regression)
# SVM in the report was built in Weka only.
# Requires: data/creditcard.csv.gz.part* (joined below), creditcard.csv.gz, or creditcard.csv
# install.packages(c("class", "e1071"))

if (!file.exists("creditcard.csv.gz") && !file.exists("creditcard.csv")) {
  parts <- list.files("data", pattern = "^creditcard\\.csv\\.gz\\.part", full.names = TRUE)
  parts <- sort(parts)
  if (length(parts) == 0) stop("Missing dataset parts in data/")
  con <- file("creditcard.csv.gz", "wb")
  for (p in parts) {
    writeBin(readBin(p, what = "raw", n = file.info(p)$size), con)
  }
  close(con)
}

data_file <- if (file.exists("creditcard.csv.gz")) {
  gzfile("creditcard.csv.gz")
} else {
  "creditcard.csv"
}
df <- read.csv(data_file)
str(df)
df$Class <- factor(df$Class, levels = c(0, 1), labels = c("NotFraud", "Fraud"))
df$Time <- NULL
table(df$Class)

set.seed(42)
n <- nrow(df)
train_idx <- sample(seq_len(n), size = floor(0.7 * n))
train <- df[train_idx, ]
test <- df[-train_idx, ]

x_cols <- setdiff(names(df), "Class")
train_x <- train[, x_cols]
test_x <- test[, x_cols]
train_y <- train$Class
test_y <- test$Class

amount_mean <- mean(train$Amount)
amount_sd <- sd(train$Amount)
train$Amount <- (train$Amount - amount_mean) / amount_sd
test$Amount <- (test$Amount - amount_mean) / amount_sd
train_x <- train[, x_cols]
test_x <- test[, x_cols]

acc <- function(pred, truth) mean(pred == truth)

library(class)
pred_k3 <- knn(train_x, test_x, train_y, k = 3)
pred_k7 <- knn(train_x, test_x, train_y, k = 7)
cat("KNN k=3 accuracy:", acc(pred_k3, test_y), "\n")
print(table(Predicted = pred_k3, Actual = test_y))
cat("KNN k=7 accuracy:", acc(pred_k7, test_y), "\n")
print(table(Predicted = pred_k7, Actual = test_y))

library(e1071)
nb <- naiveBayes(Class ~ ., data = train)
pred_nb <- predict(nb, test)
cat("Naive Bayes accuracy:", acc(pred_nb, test_y), "\n")
print(table(Predicted = pred_nb, Actual = test_y))

logit <- glm(Class ~ ., data = train, family = binomial)
prob <- predict(logit, test, type = "response")
pred_lr <- factor(ifelse(prob >= 0.5, "Fraud", "NotFraud"), levels = levels(test_y))
cat("Logistic Regression accuracy:", acc(pred_lr, test_y), "\n")
print(table(Predicted = pred_lr, Actual = test_y))

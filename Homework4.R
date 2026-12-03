install.packages("caret")
install.packages("rpart")
install.packages("rpart.plot")
install.packages("randomForest")

library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)

# question 1a: Create dataset
flowers <- datasets::iris
head(flowers)
dim(flowers)
table(flowers$Species)

# question 1b: Split data
set.seed(1400)
train_rows <- createDataPartition(
  flowers$Species, p=0.80, list = FALSE
)
train_data<- flowers[train_rows, ]
test_data <- flowers[-train_rows,]
data.frame(training_rows = nrow(train_data),
           test_rows = nrow(test_data))
table(train_data$Species)
table(test_data$Species)

# question 1c: build decision tree
control <- trainControl(method = "none")
set.seed(1401)
tree_fit <- train(
  Species ~ ., data = train_data,
  method = "rpart",
  trControl = control,
  tuneGrid = data.frame(cp = 0.01)
)
tree_fit
rpart.plot(tree_fit$finalModel, extra = 0)

# question 1d: predict
tree_pred <- predict(tree_fit, newdata = test_data)
tree_results <- data.frame(
  observed = test_data$Species,
  predicted = tree_pred
)
head(tree_results)
length(tree_pred)

# question 1e: confusion matrix
tree_cm <- confusionMatrix(
  data = tree_pred,
  reference = test_data$Species
)
tree_cm$table

# question 1f: interpret decision tree
# The first split uses Petal.Length with a cutoff of 2.4cm.
# One terminal node predicts the species setosa with Petal.Length is less than 2.4cm.

# question 2a: build three random forests
set.seed(1402)
forest_25 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 25, importance = TRUE
)
set.seed(1402)
forest_100 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 100, importance = TRUE
)
set.seed(1402)
forest_500 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control, tuneGrid = data.frame(mtry = 2),
  ntree = 500, importance = TRUE
)
forest_500

#output tells us:
# 120 samples : uses the 120 training flowers
# 4 predictions : uses all four flower measurements
# 3 classes : predicts setosa, versicolor, and virginica
# resampling: none: uses single model specified

# question 2b: compare forests
forest_comparison <- data.frame(
  trees = c(25, 100, 500),
  oob_error = c(
    forest_25$finalModel$err.rate[25, "OOB"],
    forest_100$finalModel$err.rate[100, "OOB"],
    forest_500$finalModel$err.rate[500, "OOB"]
  )
)
ggplot(forest_comparison, aes(trees, oob_error)) +
  geom_line() + geom_point(size = 3) +
  scale_x_continuous(breaks = c(25, 100, 500)) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(x = "Number of trees", y = "OOB error (proportion)",
       title = "Three random forests: same data and mtry") +
  theme_bw()

# question 2c:
# all three forests have the same lowest OOB error of 0.05.
# the error does not decrease as the number of trees increases 
# it remains constant at 5%

# question 2d: OOB error curve
oob_curve <- data.frame(
  trees = 1:500,
  oob_error = forest_500$finalModel$err.rate[, "OOB"]
)
ggplot(oob_curve, aes(trees, oob_error)) +
  geom_line() +
  scale_y_continuous(limits = c(0, NA)) +
  labs(x = "Number of trees used so far",
       y = "OOB error (proportion)",
       title = "OOB error as the 500-tree forest grows") +
  theme_bw()

# the OOB error fluctuates during the first 100 trees but stabilizes
# at around 5%. It appears to settle into a similar error range
# at approx 100 trees and remains there through 500 trees

# question 2e: varbiable importance
forest_importance <- varImp(forest_500)
plot(forest_importance)

# Petal.Width and Petal.Length have the largest displayed importance scores.
# these measurements are the most important predictors of flower species
# in the random forest

# question 2f: number of predictions and confusion matrix
forest_pred <- predict(forest_500, newdata = test_data)
length(forest_pred)
forest_cm <- confusionMatrix(
  data = forest_pred, reference = test_data$Species
)
forest_cm$table
# prediction count = 30

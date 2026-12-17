# Machine Learning FAQ

## What is the first step before building a machine learning model?

Understand the problem, define the objective, and identify the right metrics for evaluation. Agree on what success looks like with stakeholders before touching the data, and check whether machine learning is needed at all or a simple rule would do.

## How important is data cleaning in ML?

Extremely important. Clean data improves model performance and reduces the chance of misleading results. Typical steps are removing duplicates, fixing inconsistent formats and units, correcting label errors, and handling missing values and outliers.

## Should I normalize or standardize my data?

Yes, especially for models sensitive to feature scales like SVMs, KNN, and neural networks. Standardization rescales features to zero mean and unit variance; min-max normalization rescales them to a fixed range such as 0 to 1. Tree-based models are largely insensitive to feature scale.

## When should I use feature engineering?

Always consider it. Well-crafted features often yield better results than complex models. Examples include ratios, aggregates over time windows, date parts, text statistics and domain-specific transformations.

## How to handle missing values?

Use imputation techniques like mean/median imputation, or model-based imputation depending on the context. You can also add an indicator column that flags which values were missing, or drop rows or columns when the missing fraction is very large. Fit the imputer on the training data only.

## Should I balance my dataset for classification tasks?

Yes, especially if the classes are imbalanced. Techniques include resampling, SMOTE, and class-weighting. Evaluate with metrics that reflect the minority class, such as precision, recall, F1 or PR-AUC, rather than accuracy.

## How do I select features for my model?

Use domain knowledge, correlation analysis, or techniques like Recursive Feature Elimination or SHAP values. Regularization (L1) and tree-based feature importances can also rank features.

## Is it good to use all features available?

Not always. Irrelevant or redundant features can reduce performance and increase overfitting. They also slow training and make the model harder to interpret and maintain.

## How do I avoid overfitting?

Use techniques like cross-validation, regularization, pruning (for trees), and dropout (for neural nets). Collecting more data, data augmentation, simpler models and early stopping also help.

## Why is cross-validation important?

It provides a more reliable estimate of model performance by reducing bias from a single train-test split. In k-fold cross-validation the data is split into k folds and each fold serves once as the validation set; use stratified folds for classification and time-based splits for time series.

## What's a good train-test split ratio?

Common ratios are 80/20 or 70/30, but use cross-validation for more robust evaluation. With very large datasets a smaller test fraction (for example 1-5%) can still be large enough.

## Should I tune hyperparameters?

Yes. Use grid search, random search, or Bayesian optimization to improve model performance. Tune on validation data or with cross-validation, never on the test set.

## What's the difference between training and validation sets?

Training set trains the model, validation set tunes hyperparameters, and test set evaluates final performance. The test set should be touched only once, at the end, so that it gives an unbiased estimate.

## How do I know if my model is underfitting?

It performs poorly on both training and test sets, indicating it hasn't learned patterns well. Fixes include a more expressive model, better features, less regularization or longer training.

## What are signs of overfitting?

High accuracy on training data but poor generalization to test or validation data. A widening gap between training and validation loss during training is a typical sign.

## Is ensemble modeling useful?

Yes. Ensembles like Random Forests or Gradient Boosting often outperform individual models. Combining diverse models through averaging, voting or stacking reduces variance and often improves accuracy.

## When should I use deep learning?

Use it when you have large datasets, complex patterns, or tasks like image and text processing. For small tabular datasets, gradient-boosted trees are usually a stronger and cheaper baseline.

## What is data leakage and how to avoid it?

Data leakage is using future or target-related information during training. Avoid by carefully splitting and preprocessing. Fit scalers, imputers and encoders on the training split only, and make sure no feature is computed from information that would not be available at prediction time.

## How do I measure model performance?

Choose appropriate metrics: accuracy, precision, recall, F1, ROC-AUC for classification; RMSE, MAE for regression. Pick the metric that matches the business cost of each kind of error.

## Why is model interpretability important?

It builds trust, helps debug, and ensures compliance—especially important in high-stakes domains like healthcare. Tools such as SHAP, LIME, partial dependence plots and feature importances explain model behaviour.

## What is the bias-variance tradeoff?

Bias is error from overly simple assumptions, which causes underfitting; variance is error from sensitivity to the particular training sample, which causes overfitting. Increasing model complexity lowers bias but raises variance, so the goal is the complexity that minimises total error on unseen data.

## What is regularization and how do L1 and L2 differ?

Regularization adds a penalty on model weights to the loss function to discourage complex models. L1 (lasso) penalises the absolute value of weights and drives some of them to exactly zero, which performs feature selection. L2 (ridge) penalises squared weights and shrinks them smoothly without making them zero.

## How do I choose a learning rate?

Start with a common default (for example 1e-3 for Adam), then run a learning-rate range test or a small sweep on a log scale. Too high a rate makes the loss diverge or oscillate; too low makes training slow. Learning-rate schedules such as warmup followed by cosine decay usually help.

## What is gradient descent and what are its variants?

Gradient descent minimises a loss by repeatedly moving the parameters in the direction opposite to the gradient. Batch gradient descent uses the whole dataset per step, stochastic gradient descent uses one example, and mini-batch gradient descent uses small batches. Optimisers such as momentum, RMSProp and Adam adapt the step for faster convergence.

## When should I prioritise precision over recall?

Prioritise precision when false positives are costly, for example flagging legitimate emails as spam. Prioritise recall when false negatives are costly, for example missing a disease in screening. The F1 score balances the two, and moving the decision threshold trades one for the other.

## What do the ROC curve and AUC tell me?

The ROC curve plots the true positive rate against the false positive rate across all classification thresholds. The area under it (AUC) is the probability that the model ranks a random positive above a random negative: 0.5 is random guessing and 1.0 is perfect ranking. On heavily imbalanced data the precision-recall curve is often more informative.

## What is transfer learning?

Transfer learning reuses a model pretrained on a large dataset as the starting point for a new task. You either use it as a frozen feature extractor or fine-tune some or all of its layers on your data. It works well when labelled data is scarce, for example fine-tuning an ImageNet or BERT model.

## What is batch normalization?

Batch normalization normalizes the activations of a layer using the mean and variance of the current mini-batch, then applies a learned scale and shift. It stabilises and speeds up training of deep networks and allows higher learning rates. At inference time it uses running averages collected during training.

## How should I encode categorical features?

Use one-hot encoding for nominal categories with few levels and ordinal encoding when the categories have a natural order. For high-cardinality features consider target encoding (computed out-of-fold to avoid leakage), hashing, or learned embeddings. Many gradient-boosting libraries also handle categories natively.

## What is early stopping?

Early stopping monitors performance on a validation set during training and stops when it has not improved for a set number of epochs (the patience). The weights from the best epoch are kept. It is a simple and effective form of regularization for neural networks and boosting.

## What is the curse of dimensionality?

As the number of features grows, the volume of the feature space grows exponentially, so data becomes sparse and distances between points become less meaningful. Distance-based methods such as KNN suffer most. Feature selection, dimensionality reduction and more data help.

## When should I use PCA for dimensionality reduction?

Principal Component Analysis projects data onto the orthogonal directions of maximum variance. Use it to compress correlated features, speed up training, reduce noise, or visualise high-dimensional data in two or three dimensions. Standardize features first, and remember that components are harder to interpret than the original features.

## How does k-means clustering work and how do I choose k?

K-means assigns each point to the nearest of k centroids, then moves each centroid to the mean of its assigned points, repeating until assignments stop changing. Choose k with the elbow method on within-cluster variance, silhouette scores, or domain knowledge. It assumes roughly spherical clusters of similar size and needs scaled features.

## What are embeddings in machine learning?

Embeddings are dense, low-dimensional vectors that represent discrete items such as words, sentences, users or products, learned so that similar items have nearby vectors. They power semantic search, recommendations and clustering, and are usually compared with cosine similarity.

## How do I deploy and monitor a model in production?

Package the model with its preprocessing as a versioned artifact and serve it behind an API or batch job. Log inputs, predictions and latency, track model metrics once labels arrive, and alert on data drift. Use shadow deployments or A/B tests before fully replacing an existing model.

## What is data drift and how do I detect it?

Data drift is a change in the distribution of input features between training and production; concept drift is a change in the relationship between inputs and the target. Detect it by comparing feature distributions over time with statistics such as the population stability index or the Kolmogorov-Smirnov test, and by monitoring live performance. Retrain when drift degrades results.

## How do I detect and handle outliers?

Detect outliers with visual checks (box plots, scatter plots), statistical rules such as z-scores or the 1.5 IQR rule, or models such as Isolation Forest. Then decide whether they are errors to fix or remove, or genuine rare events to keep. Robust scalers and losses such as Huber loss reduce their influence.

## What is a confusion matrix?

A confusion matrix is a table of predicted versus actual classes. For binary classification it counts true positives, false positives, true negatives and false negatives. Precision, recall, specificity and accuracy are all computed from it, and it shows which classes the model confuses.

## What is the difference between bagging and boosting?

Bagging trains many models independently on bootstrap samples and averages them, which mainly reduces variance; Random Forest is the classic example. Boosting trains models sequentially, each one correcting the errors of the previous ones, which mainly reduces bias; examples are AdaBoost, XGBoost and LightGBM.

## What is retrieval-augmented generation (RAG)?

Retrieval-augmented generation answers questions with a language model that is given relevant documents retrieved at query time, usually from a vector database searched with embeddings. Grounding the model in retrieved context reduces hallucinations and lets it use private or up-to-date information without retraining. Retrieval quality, chunking and citing sources largely determine answer quality.

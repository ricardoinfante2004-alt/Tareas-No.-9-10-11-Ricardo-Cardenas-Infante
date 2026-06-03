# ─────────────────────────────────────────────
# 10 ALGORITMOS DE APRENDIZAJE SUPERVISADO EN R
# Docente: Peralta  |  Alumno: Cárdenas Infante Ricardo  |  ITCM 2026
# ─────────────────────────────────────────────

# Omitir advertencias de visualización
options(warn = -1)

# --- INSTALACIÓN Y CARGA DE PAQUETES ---
instalar_y_cargar <- function(paquetes) {
  nuevos <- paquetes[!(paquetes %in% installed.packages()[, "Package"])]
  if (length(nuevos) > 0) {
    message("Instalando paquetes requeridos: ", paste(nuevos, collapse = ", "))
    install.packages(nuevos, dependencies = TRUE, repos = "https://cloud.r-project.org")
  }
  for (pkg in paquetes) {
    suppressPackageStartupMessages(library(pkg, character.only = TRUE))
  }
}

# nnet y class (K-NN) vienen por defecto en R, gbm y otros se instalan si faltan
instalar_y_cargar(c("ggplot2", "gridExtra", "randomForest", "e1071", "nnet", "class", "MASS"))

# Definición de colores
C1 <- "#4C72B0"
C2 <- "#DD8452"
C3 <- "#55A868"

# ─────────────────────────────────────────────
# 1. REGRESIÓN LINEAL
# ─────────────────────────────────────────────
set.seed(42)
tamano <- c(50, 60, 75, 80, 90, 100, 110, 120, 130, 150, 160, 175, 200)
precio <- tamano * 1.8 + rnorm(length(tamano), mean = 0, sd = 15) + 20
df1 <- data.frame(Tamano = tamano, Precio = precio)
model1 <- lm(Precio ~ Tamano, data = df1)
coef1 <- coef(model1)

p1 <- ggplot(df1, aes(x = Tamano, y = Precio)) +
  geom_point(color = C1, size = 3) +
  geom_abline(intercept = coef1[1], slope = coef1[2], color = C2, linewidth = 1.2) +
  labs(title = "1. Regresión Lineal\nPrecio de casas vs Tamaño", x = "Tamaño (m²)", y = "Precio (miles $)") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 2. REGRESIÓN LOGÍSTICA
# ─────────────────────────────────────────────
horas <- c(1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10)
aprobado <- c(0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
df2 <- data.frame(Horas = horas, Aprobado = aprobado)
model2 <- glm(Aprobado ~ Horas, data = df2, family = binomial)

x_line <- seq(0, 11, length.out = 300)
prob_line <- predict(model2, newdata = data.frame(Horas = x_line), type = "response")
df_line2 <- data.frame(Horas = x_line, Probabilidad = prob_line)

p2 <- ggplot(df2, aes(x = Horas, y = Aprobado)) +
  geom_point(aes(color = factor(Aprobado)), size = 3, show.legend = FALSE) +
  geom_line(data = df_line2, aes(x = Horas, y = Probabilidad), color = C3, linewidth = 1.2) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "gray50") +
  scale_color_manual(values = c("0" = C1, "1" = C2)) +
  scale_y_continuous(breaks = c(0, 0.25, 0.5, 0.75, 1.0)) +
  labs(title = "2. Regresión Logística\n¿Aprobará el examen?", x = "Horas de estudio", y = "Probabilidad") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 3. ÁRBOL DE DECISIÓN (Representación Visual)
# ─────────────────────────────────────────────
segments_df <- data.frame(
  x = c(5, 5, 3, 3),
  y = c(8, 8, 5, 5),
  xend = c(3, 7, 2, 4),
  yend = c(5, 5, 2, 2)
)

labels_df <- data.frame(
  x = c(5, 3, 7, 2, 4),
  y = c(8, 5, 5, 2, 2),
  label = c("Sueldo < 57.5", "Deudas < 1.5", "Aprobado\n(100%)", "Rechazado\n(100%)", "Aprobado\n(100%)"),
  fill = c("#AED6F1", "#FFDAB9", "#A9DFBF", "#E6B0AA", "#A9DFBF")
)

p3 <- ggplot() +
  geom_segment(data = segments_df, aes(x = x, y = y, xend = xend, yend = yend), color = "gray50", linewidth = 0.8) +
  geom_label(data = labels_df, aes(x = x, y = y, label = label, fill = fill), size = 2.8, fontface = "bold") +
  scale_fill_identity() +
  xlim(1, 9) + ylim(1, 9) +
  labs(title = "3. Árbol de Decisión\nAprobación de préstamos", x = "", y = "") +
  theme_void(base_size = 9) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    axis.text = element_blank(),
    axis.ticks = element_blank()
  )

# ─────────────────────────────────────────────
# 4. BOSQUE ALEATORIO (Random Forest)
# ─────────────────────────────────────────────
set.seed(42)
X1 <- rnorm(200, mean = 0, sd = 1)
X2 <- rnorm(200, mean = 0, sd = 1)
y <- as.factor(ifelse(X1 * X2 > -0.2, 1, 0))
df4 <- data.frame(X1 = X1, X2 = X2, y = y)

rf_model <- randomForest(y ~ X1 + X2, data = df4, ntree = 50)

grid_x1 <- seq(min(X1) - 0.5, max(X1) + 0.5, length.out = 80)
grid_x2 <- seq(min(X2) - 0.5, max(X2) + 0.5, length.out = 80)
grid_df4 <- expand.grid(X1 = grid_x1, X2 = grid_x2)
grid_df4$pred <- predict(rf_model, grid_df4)

p4 <- ggplot() +
  geom_tile(data = grid_df4, aes(x = X1, y = X2, fill = pred), alpha = 0.3) +
  geom_point(data = df4, aes(x = X1, y = X2, color = y), size = 1.5) +
  scale_fill_manual(values = c("0" = "#AED6F1", "1" = "#FFDAB9"), guide = "none") +
  scale_color_manual(values = c("0" = C1, "1" = C2), name = "Clase") +
  labs(title = "4. Bosque Aleatorio\nDetección de fraude", x = "X1", y = "X2") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 5. SVM (Support Vector Machines)
# ─────────────────────────────────────────────
set.seed(5)
X1 <- rnorm(100, mean = 0, sd = 1)
X2 <- rnorm(100, mean = 0, sd = 1)
y <- as.factor(ifelse(X1 + X2 > 0.3, 1, 0))
df5 <- data.frame(X1 = X1, X2 = X2, y = y)

svm_model <- svm(y ~ X1 + X2, data = df5, kernel = "linear", cost = 1)

grid_df5 <- expand.grid(X1 = grid_x1, X2 = grid_x2)
grid_df5$pred <- predict(svm_model, grid_df5)

sv_indices <- svm_model$index
sv_df <- df5[sv_indices, ]

w <- colSums(svm_model$coefs * svm_model$SV)
b <- -svm_model$rho

x1_vals <- seq(min(X1), max(X1), length.out = 100)
x2_hp <- -(w[1] * x1_vals + b) / w[2]
x2_margin_plus <- -(w[1] * x1_vals + b - 1) / w[2]
x2_margin_minus <- -(w[1] * x1_vals + b + 1) / w[2]
lines_df <- data.frame(X1 = x1_vals, HP = x2_hp, MarginPlus = x2_margin_plus, MarginMinus = x2_margin_minus)

p5 <- ggplot() +
  geom_tile(data = grid_df5, aes(x = X1, y = X2, fill = pred), alpha = 0.3) +
  geom_point(data = df5, aes(x = X1, y = X2, color = y), size = 1.5) +
  geom_point(data = sv_df, aes(x = X1, y = X2), shape = 21, size = 3, stroke = 1.2, color = "black", fill = NA) +
  geom_line(data = lines_df, aes(x = X1, y = HP), color = "black", linewidth = 1) +
  geom_line(data = lines_df, aes(x = X1, y = MarginPlus), color = "gray50", linetype = "dashed") +
  geom_line(data = lines_df, aes(x = X1, y = MarginMinus), color = "gray50", linetype = "dashed") +
  scale_fill_manual(values = c("0" = "#AED6F1", "1" = "#FFDAB9"), guide = "none") +
  scale_color_manual(values = c("0" = C1, "1" = C2), name = "Clase") +
  labs(title = "5. SVM — Margen Máximo\nClasificación lineal", x = "X1", y = "X2") +
  coord_cartesian(ylim = range(X2)) +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 6. K-NN (K=5)
# ─────────────────────────────────────────────
set.seed(10)
X1 <- rnorm(150, mean = 0, sd = 1)
X2 <- rnorm(150, mean = 0, sd = 1)
y <- as.factor(ifelse(X1 + X2 > -0.2, 1, 0))
df6 <- data.frame(X1 = X1, X2 = X2, y = y)

grid_df6 <- expand.grid(X1 = grid_x1, X2 = grid_x2)
train_mat <- as.matrix(df6[, c("X1", "X2")])
grid_mat <- as.matrix(grid_df6[, c("X1", "X2")])
grid_df6$pred <- knn(train_mat, grid_mat, cl = df6$y, k = 5)

nuevo_punto <- c(0.5, 0.5)
dists <- sqrt((df6$X1 - nuevo_punto[1])^2 + (df6$X2 - nuevo_punto[2])^2)
nn_indices <- order(dists)[1:5]
nn_df <- df6[nn_indices, ]

p6 <- ggplot() +
  geom_tile(data = grid_df6, aes(x = X1, y = X2, fill = pred), alpha = 0.3) +
  geom_point(data = df6, aes(x = X1, y = X2, color = y), size = 1.5) +
  geom_segment(data = nn_df, aes(x = X1, y = X2, xend = nuevo_punto[1], yend = nuevo_punto[2]), linetype = "dotted", color = "black") +
  geom_point(aes(x = nuevo_punto[1], y = nuevo_punto[2]), shape = 24, fill = "black", color = "black", size = 3) +
  scale_fill_manual(values = c("0" = "#AED6F1", "1" = "#FFDAB9"), guide = "none") +
  scale_color_manual(values = c("0" = C1, "1" = C2), name = "Clase") +
  labs(title = "6. K-NN (K=5)\nClasificación por vecindad", x = "X1", y = "X2") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 7. NAIVE BAYES
# ─────────────────────────────────────────────
palabras <- c("oferta", "gratis", "dinero", "ganador", "banco", "urgente", "amigo", "trabajo", "reunión", "proyecto")
freq_spam <- c(0.85, 0.78, 0.72, 0.68, 0.55, 0.62, 0.10, 0.12, 0.08, 0.05)
freq_ham  <- c(0.10, 0.08, 0.15, 0.05, 0.20, 0.07, 0.45, 0.55, 0.60, 0.65)

df7 <- data.frame(
  Palabra = rep(palabras, 2),
  Frecuencia = c(freq_spam, freq_ham),
  Tipo = rep(c("SPAM", "NO SPAM"), each = length(palabras))
)

p7 <- ggplot(df7, aes(x = reorder(Palabra, -Frecuencia), y = Frecuencia, fill = Tipo)) +
  geom_col(position = "dodge", alpha = 0.85) +
  scale_fill_manual(values = c("SPAM" = C2, "NO SPAM" = C1)) +
  ylim(0, 1.05) +
  labs(title = "7. Naive Bayes\nPalabras en emails (Spam)", x = "Palabra", y = "Frecuencia") +
  theme_minimal(base_size = 9) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5),
    axis.text.x = element_text(angle = 40, hjust = 1)
  )

# ─────────────────────────────────────────────
# 8. GRADIENT BOOSTING (Curva de Accuracy Simulación)
# ─────────────────────────────────────────────
set.seed(42)
n_estimators <- c(1, 5, 10, 20, 50, 100, 150, 200)
train_acc <- 0.72 + 0.27 * (1 - exp(-n_estimators / 15))
test_acc <- 0.70 + 0.23 * (1 - exp(-n_estimators / 25)) - 0.02 * (n_estimators / 200)
train_acc <- pmin(1.0, train_acc + rnorm(length(n_estimators), 0, 0.005))
test_acc <- pmin(0.95, test_acc + rnorm(length(n_estimators), 0, 0.005))

df8 <- data.frame(
  Estimadores = rep(n_estimators, 2),
  Accuracy = c(train_acc, test_acc),
  Conjunto = rep(c("Entrenamiento", "Prueba"), each = length(n_estimators))
)

p8 <- ggplot(df8, aes(x = Estimadores, y = Accuracy, color = Conjunto)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  scale_color_manual(values = c("Entrenamiento" = C1, "Prueba" = C2)) +
  ylim(0.7, 1.02) +
  labs(title = "8. Gradient Boosting\nMejora con estimadores", x = "Estimadores", y = "Accuracy") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 9. RED NEURONAL ARTIFICIAL (ANN)
# ─────────────────────────────────────────────
set.seed(7)
r <- runif(250, 0, 2.5)
theta <- runif(250, 0, 2 * pi)
X1 <- r * cos(theta)
X2 <- r * sin(theta)
y <- as.factor(ifelse(r < 1.2, 0, 1))
df9 <- data.frame(X1 = X1, X2 = X2, y = y)

ann_model <- nnet(y ~ X1 + X2, data = df9, size = 6, decay = 0.05, maxiter = 250, trace = FALSE)

grid_df9 <- expand.grid(X1 = grid_x1, X2 = grid_x2)
grid_df9$pred <- predict(ann_model, grid_df9, type = "class")

p9 <- ggplot() +
  geom_tile(data = grid_df9, aes(x = X1, y = X2, fill = factor(pred)), alpha = 0.3) +
  geom_point(data = df9, aes(x = X1, y = X2, color = y), size = 1.5) +
  scale_fill_manual(values = c("0" = "#AED6F1", "1" = "#FFDAB9"), guide = "none") +
  scale_color_manual(values = c("0" = C1, "1" = C2), name = "Clase") +
  labs(title = "9. Red Neuronal (ANN)\nFrontera de decisión no lineal", x = "X1", y = "X2") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# 10. LDA (Análisis Discriminante Lineal)
# ─────────────────────────────────────────────
iris_model <- lda(Species ~ ., data = iris)
lda_projected <- as.matrix(iris[, 1:4]) %*% iris_model$scaling
df10 <- data.frame(
  LD1 = lda_projected[, 1],
  LD2 = lda_projected[, 2],
  Species = iris$Species
)

p10 <- ggplot(df10, aes(x = LD1, y = LD2, color = Species)) +
  geom_point(size = 2.5, alpha = 0.8) +
  scale_color_manual(values = c("setosa" = C1, "versicolor" = C2, "virginica" = C3)) +
  labs(title = "10. LDA — Iris dataset\nProyección lineal discriminante", x = "LD1", y = "LD2") +
  theme_minimal(base_size = 9) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

# ─────────────────────────────────────────────
# ENSAMBLAR Y DIBUJAR LA CUADRÍCULA 2x5
# ─────────────────────────────────────────────
grid.arrange(
  p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
  ncol = 5,
  top = grid::textGrob(
    "10 Algoritmos de Aprendizaje Supervisado — Ejemplos con gráficas\nDocente: Peralta  |  Alumno: Cárdenas Infante Ricardo  |  ITCM 2026",
    gp = grid::gpar(fontsize = 14, fontface = "bold")
  )
)

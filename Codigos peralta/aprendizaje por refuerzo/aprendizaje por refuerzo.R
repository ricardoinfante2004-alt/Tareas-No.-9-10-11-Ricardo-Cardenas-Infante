# ==========================================
# IMPORTAR LIBRERÍAS
# ==========================================

# Función para cargar e instalar automáticamente ggplot2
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

instalar_y_cargar(c("ggplot2"))

# ==========================================
# DEFINIR EL LABERINTO
# ==========================================

# 0 = Camino libre, 1 = Pared / Obstáculo
maze <- matrix(c(
  0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  1, 1, 1, 0, 1, 0, 1, 1, 0, 1,
  1, 0, 0, 0, 0, 0, 1, 0, 0, 1,
  1, 0, 1, 1, 1, 1, 1, 0, 1, 1,
  1, 0, 1, 0, 0, 0, 0, 0, 1, 1,
  1, 0, 1, 0, 1, 1, 1, 0, 1, 1,
  1, 0, 1, 0, 1, 0, 0, 0, 1, 1,
  1, 0, 1, 0, 1, 0, 1, 0, 0, 1,
  1, 1, 1, 0, 1, 1, 1, 1, 0, 0
), nrow = 10, ncol = 10, byrow = TRUE)

# Coordenadas en R son 1-basadas
start <- c(1, 1)
goal <- c(10, 10)

# ==========================================
# PARÁMETROS DE APRENDIZAJE POR REFUERZO
# ==========================================

num_episodes <- 5000
alpha <- 0.1
gamma <- 0.9
epsilon <- 0.5

reward_fire <- -10
reward_goal <- 50
reward_step <- -1

# Acciones en R (Desplazamiento en fila y columna)
# 1: Izquierda, 2: Derecha, 3: Arriba, 4: Abajo
actions <- list(
  c(0, -1),
  c(0, 1),
  c(-1, 0),
  c(1, 0)
)

# Inicializar Tabla Q (Dimensiones: 10 x 10 x 4)
Q <- array(0, dim = c(nrow(maze), ncol(maze), length(actions)))

# ==========================================
# FUNCIÓN PARA VALIDAR MOVIMIENTOS
# ==========================================

is_valid <- function(pos) {
  r <- pos[1]
  c <- pos[2]
  
  if (r < 1 || r > nrow(maze)) return(FALSE)
  if (c < 1 || c > ncol(maze)) return(FALSE)
  if (maze[r, c] == 1) return(FALSE)
  
  return(TRUE)
}

# ==========================================
# ELEGIR ACCIÓN (Política Epsilon-Greedy)
# ==========================================

choose_action <- function(state, eps) {
  if (runif(1) < eps) {
    return(sample(1:length(actions), 1))
  } else {
    q_vals <- Q[state[1], state[2], ]
    # Si todos los valores Q son idénticos (ej. al inicio), aleatorizar
    if (all(q_vals == q_vals[1])) {
      return(sample(1:length(actions), 1))
    }
    return(which.max(q_vals))
  }
}

# ==========================================
# ENTRENAMIENTO Q-LEARNING
# ==========================================

rewards_all_episodes <- numeric(num_episodes)

message("Entrenando al agente con Q-Learning (5000 episodios)...")

for (episode in 1:num_episodes) {
  state <- start
  total_rewards <- 0
  done <- FALSE
  
  while (!done) {
    action_idx <- choose_action(state, epsilon)
    action <- actions[[action_idx]]
    
    next_state <- state + action
    
    # Evaluar la recompensa y el estado de término
    if (!is_valid(next_state)) {
      reward <- reward_fire
      done <- TRUE
    } else if (all(next_state == goal)) {
      reward <- reward_goal
      done <- TRUE
    } else {
      reward <- reward_step
    }
    
    # Actualizar la tabla Q
    old_value <- Q[state[1], state[2], action_idx]
    
    if (is_valid(next_state)) {
      next_max <- max(Q[next_state[1], next_state[2], ])
    } else {
      next_max <- 0
    }
    
    Q[state[1], state[2], action_idx] <- old_value + alpha * (
      reward + gamma * next_max - old_value
    )
    
    state <- next_state
    total_rewards <- total_rewards + reward
  }
  
  # Decaimiento del factor de exploración
  epsilon <- max(0.01, epsilon * 0.995)
  rewards_all_episodes[episode] <- total_rewards
}

message("Entrenamiento completado.")

# ==========================================
# OBTENER LA RUTA ÓPTIMA
# ==========================================

get_optimal_path <- function(Q, start, goal, actions, maze, max_steps = 200) {
  path <- list(start)
  state <- start
  visited <- list(start)
  
  for (step in 1:max_steps) {
    if (all(state == goal)) {
      break
    }
    
    best_action <- NULL
    best_value <- -Inf
    
    for (idx in 1:length(actions)) {
      move <- actions[[idx]]
      next_state <- state + move
      
      in_bounds <- next_state[1] >= 1 && next_state[1] <= nrow(maze) &&
                   next_state[2] >= 1 && next_state[2] <= ncol(maze)
      
      if (in_bounds) {
        is_path <- maze[next_state[1], next_state[2]] == 0
        is_visited <- any(sapply(visited, function(v) all(v == next_state)))
        
        if (is_path && !is_visited) {
          q_val <- Q[state[1], state[2], idx]
          if (q_val > best_value) {
            best_value <- q_val
            best_action <- idx
          }
        }
      }
    }
    
    if (is.null(best_action)) {
      break
    }
    
    move <- actions[[best_action]]
    state <- state + move
    path <- c(path, list(state))
    visited <- c(visited, list(state))
  }
  
  return(path)
}

optimal_path <- get_optimal_path(Q, start, goal, actions, maze)

# ==========================================
# GRAFICAR LABERINTO Y RUTA ÓPTIMA
# ==========================================

plot_maze_with_path <- function(path, maze, start, goal) {
  
  # Convertir la matriz del laberinto a DataFrame para ggplot2
  maze_df <- expand.grid(Col = 1:ncol(maze), Row = 1:nrow(maze))
  maze_df$Value <- as.vector(t(maze))
  
  # Convertir la lista de la ruta a DataFrame
  path_rows <- sapply(path, function(p) p[1])
  path_cols <- sapply(path, function(p) p[2])
  path_df <- data.frame(Row = path_rows, Col = path_cols)
  
  # Gráfico utilizando ggplot2
  p <- ggplot(maze_df, aes(x = Col, y = Row)) +
    # Dibujar las celdas del laberinto (0 = camino claro, 1 = pared verde)
    geom_tile(aes(fill = factor(Value)), color = "gray80") +
    scale_fill_manual(values = c("0" = "#eef8ea", "1" = "#a8c79c"), guide = "none") +
    
    # Dibujar la ruta de aprendizaje aprendida
    geom_path(data = path_df, aes(x = Col, y = Row, color = "Ruta aprendida"), linewidth = 1.8) +
    
    # Dibujar punto de Inicio
    geom_point(aes(x = start[2], y = start[1], shape = "Inicio"), color = "#27AE60", size = 6, fill = "#2E7D32", stroke = 1.5) +
    
    # Dibujar punto de Meta
    geom_point(aes(x = goal[2], y = goal[1], shape = "Meta"), color = "#1E8449", size = 8, fill = "#1B5E20", stroke = 1.5) +
    
    # Configuraciones estéticas del gráfico
    scale_shape_manual(name = "Puntos de Control", values = c("Inicio" = 21, "Meta" = 24)) +
    scale_color_manual(name = "Trayectoria", values = c("Ruta aprendida" = "#1F77B4")) +
    scale_y_reverse(breaks = 1:10) +
    scale_x_continuous(breaks = 1:10, position = "top") +
    labs(title = "Q-Learning en Laberinto (R)", x = "Columnas", y = "Filas") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      panel.grid.major = element_line(color = "gray90"),
      panel.grid.minor = element_blank()
    )
  
  print(p)
}

plot_maze_with_path(optimal_path, maze, start, goal)

# ==========================================
# GRAFICAR EVOLUCIÓN DE RECOMPENSAS
# ==========================================

plot_rewards <- function(rewards) {
  rewards_df <- data.frame(Episode = 1:length(rewards), Reward = rewards)
  
  p <- ggplot(rewards_df, aes(x = Episode, y = Reward)) +
    geom_line(color = "#1F77B4", alpha = 0.8) +
    labs(title = "Recompensas por episodio (R)", x = "Episodios", y = "Recompensa") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
      panel.grid.major = element_line(color = "gray90")
    )
  print(p)
}

plot_rewards(rewards_all_episodes)

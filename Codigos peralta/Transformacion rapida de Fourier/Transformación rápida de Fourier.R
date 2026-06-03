# ==========================================
# TRANSFORMADA RÁPIDA DE FOURIER (FFT) EN R
# ==========================================

# Función recursiva de la FFT
fft_recursive <- function(a) {
  n <- length(a)
  
  # Caso base: si la entrada contiene solo un elemento
  if (n == 1) {
    return(a[1])
  }
  
  # Almacenar las n raíces de la unidad complejas
  theta <- -2 * pi / n
  w <- complex(real = cos(theta * 0:(n - 1)), imaginary = sin(theta * 0:(n - 1)))
  
  # Separar los coeficientes
  # En R 1-basado:
  # Los índices impares de R (1, 3, 5...) corresponden a índices pares en Python (0, 2, 4...)
  # Los índices pares de R (2, 4, 6...) corresponden a índices impares en Python (1, 3, 5...)
  Aeven <- a[seq(1, n, by = 2)]
  Aodd  <- a[seq(2, n, by = 2)]
  
  # Llamada recursiva para coeficientes pares (Python-wise)
  Yeven <- fft_recursive(Aeven)
  
  # Llamada recursiva para coeficientes impares (Python-wise)
  Yodd <- fft_recursive(Aodd)
  
  # Inicializar el vector para almacenar y0, y1, ..., yn-1
  Y <- complex(n)
  
  middle <- n / 2
  for (k in 0:(middle - 1)) {
    # Los coeficientes intermedios calculados por mariposas FFT
    w_yodd_k <- w[k + 1] * Yodd[k + 1]
    yeven_k  <- Yeven[k + 1]
    
    Y[k + 1]          <- yeven_k + w_yodd_k
    Y[k + 1 + middle] <- yeven_k - w_yodd_k
  }
  
  return(Y)
}

# ==========================================
# CÓDIGO DE PRUEBA (DRIVER CODE)
# ==========================================
if (TRUE) {
  a <- c(1, 2, 3, 4)
  message("Señal de entrada: ", paste(a, collapse = ", "))
  
  b <- fft_recursive(a)
  
  message("Resultado de la FFT:")
  for (B in b) {
    # Formatear números complejos para mejor visualización
    print(B)
  }
}

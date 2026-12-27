{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "3431319e-2e6b-43c1-a2f6-61ccba592c21",
   "metadata": {},
   "source": [
    "## Evaluating a vectorial function on CPU and GPU"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "bbeed9b9-4f98-49ed-8532-4dff9bf52a72",
   "metadata": {},
   "outputs": [],
   "source": [
    "import cupy as cp\n",
    "from cupyx.profiler import benchmark\n",
    "import time\n",
    "import torch"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "0d142183-b6bb-42e7-ba9d-35bf0f91dc0c",
   "metadata": {},
   "source": [
    "### CPU: plain and numpy"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "b92dd336-9997-4323-80e4-f285e9cc2db2",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "float64\n",
      "7.11 ms ± 111 µs per loop (mean ± std. dev. of 2 runs, 5 loops each)\n",
      "17.7 ms ± 17.6 µs per loop (mean ± std. dev. of 2 runs, 5 loops each)\n",
      "17.7 ms ± 46 µs per loop (mean ± std. dev. of 2 runs, 5 loops each)\n"
     ]
    }
   ],
   "source": [
    "import numpy as np\n",
    "from numba import njit, jit\n",
    "\n",
    "# Python plain implementation w/ numba \n",
    "@njit\n",
    "def grade2_vector(x, y, a, b, c):\n",
    "    z = np.zeros(x.size)\n",
    "    for i in range(x.size):\n",
    "        z[i] = a*x[i]*x[i] + b*y[i] + c\n",
    "    return z\n",
    "\n",
    "# Numpy ufunc\n",
    "def grade2_ufunc(x, y, a, b, c):\n",
    "    return a*x**2 + b*y + c\n",
    "\n",
    "# size of the vectors\n",
    "size = 5_000_000\n",
    "\n",
    "# allocating and populating the vectors\n",
    "a_cpu = np.random.rand(size)\n",
    "b_cpu = np.random.rand(size)\n",
    "c_cpu = np.zeros(size)\n",
    "\n",
    "a = 3.5\n",
    "b = 2.8\n",
    "c = 10\n",
    "\n",
    "# Printing input values\n",
    "#print(a_cpu)\n",
    "#print(b_cpu)\n",
    "# Random function in Numpy always use float64\n",
    "print(a_cpu.dtype)\n",
    "\n",
    "c_cpu = grade2_vector(a_cpu, b_cpu, a, b, c)\n",
    "\n",
    "\n",
    "# Evaluating the time\n",
    "\n",
    "# Numba Python: huge improvement, better that numpy code\n",
    "%timeit -n 5 -r 2 grade2_vector(a_cpu, b_cpu, a, b, c)\n",
    "\n",
    "# w/ a numpy ufunc manually coded\n",
    "%timeit -n 5 -r 2 grade2_ufunc(a_cpu, b_cpu, a, b, c)\n",
    "\n",
    "# using the general numpy ufunc \n",
    "%timeit -n 5 -r 2 a*a_cpu**2 + b*b_cpu + c"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "08cdea7d-03f2-48c7-8b52-9e90dbce1a8d",
   "metadata": {},
   "source": [
    "## Apartado a) CuPy con copia `CPU -> GPU` vs creado directamente en `GPU` (sin copia)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "6a46e563-5f55-44fc-870e-0ee1db9f1ceb",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "CuPy SIN copia de datos:\n",
      "grade2_cupy_no_copy :    CPU:    32.031 us   +/-  2.587 (min:    29.999 / max:    39.420) us     GPU-0:  3360.698 us   +/-  1.601 (min:  3359.232 / max:  3365.248) us\n",
      "\n",
      "CuPy CON copia de datos:\n",
      "grade2_cupy_with_copy:    CPU: 17564.063 us   +/- 263.595 (min: 16782.195 / max: 17735.700) us     GPU-0: 17568.566 us   +/- 263.837 (min: 16786.049 / max: 17740.160) us\n"
     ]
    }
   ],
   "source": [
    "def grade2_cupy_no_copy(x_gpu, y_gpu, a, b, c):\n",
    "    return a * x_gpu**2 + b * y_gpu + c\n",
    "\n",
    "def grade2_cupy_with_copy(x_cpu, y_cpu, a, b, c):\n",
    "    # Copia CPU -> GPU\n",
    "    x_gpu = cp.asarray(x_cpu)\n",
    "    y_gpu = cp.asarray(y_cpu)\n",
    "    # Cálculo en GPU\n",
    "    z_gpu = a * x_gpu**2 + b * y_gpu + c\n",
    "    # Copia GPU -> CPU\n",
    "    return cp.asnumpy(z_gpu)\n",
    "\n",
    "# Caso 1: Sin copia (arrays creados directamente en GPU en float64)\n",
    "a_gpu = cp.random.rand(size)\n",
    "b_gpu = cp.random.rand(size)\n",
    "\n",
    "t_cupy_nocopy = benchmark(grade2_cupy_no_copy, (a_gpu, b_gpu, a, b, c), n_repeat=10, n_warmup=2)\n",
    "print(\"CuPy SIN copia de datos:\")\n",
    "print(t_cupy_nocopy)\n",
    "\n",
    "# Caso 2: Con copia CPU <-> GPU\n",
    "t_cupy_copy = benchmark(grade2_cupy_with_copy, (a_cpu, b_cpu, a, b, c), n_repeat=10, n_warmup=2)\n",
    "print(\"\\nCuPy CON copia de datos:\")\n",
    "print(t_cupy_copy)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "26616bda-f5dd-4efd-bf68-f4e41da99633",
   "metadata": {},
   "source": [
    "## Apartado b) PyTorch"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "4308fcca-a387-4b11-bfc4-17ac73486dd8",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Dispositivo PyTorch: cuda\n",
      "PyTorch SIN copia de datos: 0.820 ms\n",
      "PyTorch CON copia de datos: 17.925 ms\n"
     ]
    }
   ],
   "source": [
    "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
    "print(\"Dispositivo PyTorch:\", device)\n",
    "\n",
    "def grade2_torch_no_copy(x_gpu, y_gpu, a, b, c):\n",
    "    return a * x_gpu**2 + b * y_gpu + c\n",
    "\n",
    "def grade2_torch_with_copy(x_cpu, y_cpu, a, b, c):\n",
    "    # Copia CPU -> GPU\n",
    "    x_gpu = torch.from_numpy(x_cpu).to(device)\n",
    "    y_gpu = torch.from_numpy(y_cpu).to(device)\n",
    "    # Cálculo en GPU\n",
    "    z_gpu = a * x_gpu**2 + b * y_gpu + c\n",
    "    # Copia GPU -> CPU\n",
    "    return z_gpu.cpu().numpy()\n",
    "\n",
    "# Caso 1: Sin copia (tensores creados directamente en GPU en float64)\n",
    "a_t_gpu = torch.rand(size, device=device, dtype=torch.float64)\n",
    "b_t_gpu = torch.rand(size, device=device, dtype=torch.float64)\n",
    "\n",
    "# Warm-up\n",
    "for _ in range(2):\n",
    "    _ = grade2_torch_no_copy(a_t_gpu, b_t_gpu, a, b, c)\n",
    "torch.cuda.synchronize()\n",
    "\n",
    "n_repeat = 10\n",
    "t0 = time.perf_counter()\n",
    "for _ in range(n_repeat):\n",
    "    _ = grade2_torch_no_copy(a_t_gpu, b_t_gpu, a, b, c)\n",
    "torch.cuda.synchronize()\n",
    "t_torch_nocopy = (time.perf_counter() - t0) / n_repeat\n",
    "\n",
    "# Caso 2: Con copia CPU <-> GPU\n",
    "# Warm-up\n",
    "for _ in range(2):\n",
    "    _ = grade2_torch_with_copy(a_cpu, b_cpu, a, b, c)\n",
    "torch.cuda.synchronize()\n",
    "\n",
    "t0 = time.perf_counter()\n",
    "for _ in range(n_repeat):\n",
    "    _ = grade2_torch_with_copy(a_cpu, b_cpu, a, b, c)\n",
    "torch.cuda.synchronize()\n",
    "t_torch_copy = (time.perf_counter() - t0) / n_repeat\n",
    "\n",
    "print(\"PyTorch SIN copia de datos: {:.3f} ms\".format(t_torch_nocopy * 1000))\n",
    "print(\"PyTorch CON copia de datos: {:.3f} ms\".format(t_torch_copy * 1000))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "1a5678f5-c9a0-4286-967e-b184f037bf39",
   "metadata": {},
   "source": [
    "### Análisis de resultados\n",
    "\n",
    "| Implementación | Dispositivo | Tiempo medio | Aceleración vs. NumPy |\n",
    "| :--- | :--- | :---: | :---: |\n",
    "| NumPy (ufunc) | CPU | 17.700 ms | 1.0x |\n",
    "| Numba (`@njit`) | CPU | 7.110 ms | 2.5x |\n",
    "| CuPy **sin** copia | GPU | 3.361 ms | 5.3x |\n",
    "| CuPy **con** copia | GPU | 17.569 ms | 1.0x |\n",
    "| PyTorch **sin** copia | GPU | 0.820 ms | 21.6x |\n",
    "| PyTorch **con** copia | GPU | 17.925 ms | 1.0x |\n",
    "\n",
    "1. **Rendimiento en GPU sin copia de datos:** Cuando los datos ya residen en la memoria de la GPU, ambas librerías aceleran notablemente el cálculo respecto a la CPU gracias al paralelismo masivo de la GPU. **CuPy** reduce el tiempo a `3.361 ms` (más de 5 veces más rápido que NumPy y más del doble que Numba), mientras que **PyTorch** alcanza `0.820 ms` (casi 22 veces más rápido que NumPy y ~8.7x más rápido que Numba).\n",
    "2. **Diferencia entre PyTorch y CuPy sin copia:** La expresión `a * x**2 + b * y + c` está limitada por el ancho de banda de memoria (*memory-bound*). En CuPy, cada operación elemental (`**`, `*`, `+`) lanza un kernel independiente y genera arrays intermedios en la memoria global de la GPU. PyTorch optimiza mejor el despacho de kernels y la gestión de memoria intermedia (mediante su *caching allocator* y operaciones más eficientes), reduciendo considerablemente esa sobrecarga.\n",
    "3. **Impacto de la transferencia de datos (CPU ↔ GPU):** Al incluir la copia de los dos vectores de entrada (`x`, `y`) hacia la GPU y la devolución del vector resultado (`z`) a la CPU (~120 MB en total en `float64`), tanto CuPy (`17.569 ms`) como PyTorch (`17.925 ms`) pierden toda su ventaja: tardan prácticamente lo mismo que NumPy en CPU y más del doble que Numba. Esto se debe a que la función cuadrática tiene una **intensidad aritmética muy baja** (pocas operaciones matemáticas por cada byte transferido), por lo que el cuello de botella del bus PCIe domina casi todo el tiempo de ejecución (~ 14–17 ms solo en transferencias).\n",
    "\n",
    "**Conclusión:** Para aprovechar realmente una GPU conviene mantener los datos en su memoria y encadenar múltiples cálculos sobre ellos, evitando transferencias constantes entre CPU y GPU para operaciones simples."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ea3eb680-9b2e-4dbc-8086-e9dbbd23f54a",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3.8 (GPU)",
   "language": "python",
   "name": "gpu"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.17"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}

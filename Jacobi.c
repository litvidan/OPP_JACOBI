#include <float.h>
#include <malloc.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define x0 -1.0
#define y0 -1.0
#define z0 -1.0
#define Dx 2.0
#define Dy 2.0
#define Dz 2.0
#define A 100000.0
#define E (double)(1.0E-8)

#define IND(i,j,k) ((i) * N * N + (j) * N + (k))
#define MAX(a,b) (((a) > (b)) ? (a) : (b))

double nextStep(double*, double*, long long int, long long int, double, double, double, long long int);
double delta(double*, double, double, double, long long int);

int main(int argc, char** argv)
{
	int size,
		rank;

	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);

	clock_t start, end;

	int N = atoll(argv[1]),//Сетка формируется разбиением каждого измерения на равное количество частей
		          chunkSize = N / size,
		          chunkStart = chunkSize * rank;
	double* phiCurrent = (double*)malloc(N * N * (chunkSize + 2) * sizeof(double)),
		  * phiNext    = (double*)malloc(N * N * (chunkSize + 2) * sizeof(double)),//+2, т.к от других процессов будут получаться пограничные значения
		  * result;
	result = (double*)malloc(N * N * N * sizeof(double));
	double Hx = Dx / (N - 1),
		   Hy = Dy / (N - 1),
		   Hz = Dz / (N - 1),
		   x,
		   y,
		   z,
		   difference,
		   localMaxDifference,
		   globalMaxDifference;

	MPI_Request req[4];

	start = clock();

	//Заполнение значениями искомой функции на границе области и начальным приближением во внутренней части
	for (long long int i = 0; i < chunkSize + 2; i++) {
		z = z0 + (chunkStart - 1 + i) * Hz;
		for (long long int j = 0; j < N; j++) {
			y = y0 + j * Hy;
			for (long long int k = 0; k < N; k++) {
				x = x0 + k * Hx;
				if (z == z0 || z == z0 + Dz || j == 0 || j == N - 1 || k == 0 || k == N - 1) {
					phiCurrent[IND(i, j, k)] = x * x + y * y + z * z;
				}
				else {
					phiCurrent[IND(i, j, k)] = 0;
				}
			}
		}
	}

	//Пересчитываем значения
	do {
		localMaxDifference = DBL_MIN;

		//Даём нижний слой решётки и принимаем верхний
		if (rank != 0) {
			MPI_Isend(phiCurrent + N * N, N * N, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &req[0]);
			MPI_Irecv(phiCurrent        , N * N, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &req[1]);
		}

		//Даём верхний слой решётки и принимаем нижний
		if (rank != size - 1) {
			MPI_Isend(phiCurrent + N * N * chunkSize      , N * N, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &req[2]);
			MPI_Irecv(phiCurrent + N * N * (chunkSize + 1), N * N, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &req[3]);
		}

		//Вычисляем очередное приближение в середине "куска" решётки путём проходки по слоям этого самого "куска" 
		for (long long int i = 2; i < chunkSize; i++) {
			difference = nextStep(phiCurrent, phiNext, i, chunkStart, Hx, Hy, Hz, N);
			localMaxDifference = MAX(difference, localMaxDifference);
		}

		//Дожидаемся окончания обмена пограничными слоями
		if (rank != 0)        MPI_Waitall(2, req    , MPI_STATUSES_IGNORE);
		if (rank != size - 1) MPI_Waitall(2, req + 2, MPI_STATUSES_IGNORE);

		//Вычисляем приближение в нижнем слое куска
		difference = nextStep(phiCurrent, phiNext, 1, chunkStart, Hx, Hy, Hz, N);
		localMaxDifference = MAX(difference, localMaxDifference);

		//Вычисляем приближение в вехнем слое куска
		difference = nextStep(phiCurrent, phiNext, chunkSize, chunkStart, Hx, Hy, Hz, N);
		localMaxDifference = MAX(difference, localMaxDifference);

		//Находим наименьшую разницу среди всех узлов
		MPI_Allreduce(&localMaxDifference, &globalMaxDifference, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	} while (globalMaxDifference > E);


	//Собираем результаты вычислений каждого куска
	MPI_Gather(phiCurrent + N * N, chunkSize * N * N, MPI_DOUBLE, result, chunkSize * N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	

	end = clock();


	if (rank == 0) {
		printf("Time taken: %lf\n", (double)(end - start) / CLOCKS_PER_SEC);
		printf("Delta: %lf\n", delta(result, Hx, Hy, Hz, N));
	}

	free(phiCurrent);
	free(phiNext);
	if (rank == 0) free(result);

	MPI_Finalize();

	return 0;
}


double nextStep(double* phiCurrent, double* phiNext, long long int layerIndex, long long int chunkStart, double Hx, double Hy, double Hz, long long int N) {
	double x, y, z;
	double difference = DBL_MIN;
	double coeff = 1.0 / (2.0 / (Hx * Hx) + 2.0 / (Hy * Hy) + 2.0 / (Hz * Hz) + A);

	z = z0 + (layerIndex + chunkStart) * Hz;
	for (long long int i = 1; i < N - 1; i++) {
		y = y0 + i * Hy;
		for (long long int j = 1; j < N - 1; j++) {
			x = x0 + j * Hx;
			phiNext[IND(layerIndex, i, j)] = coeff * (
				(phiCurrent[IND(layerIndex, i + 1, j)] + phiCurrent[IND(layerIndex, i - 1, j)]) / (Hx * Hx) +
				(phiCurrent[IND(layerIndex, i, j + 1)] + phiCurrent[IND(layerIndex, i, j - 1)]) / (Hy * Hy) +
				(phiCurrent[IND(layerIndex + 1, i, j)] + phiCurrent[IND(layerIndex - 1, i, j)]) / (Hz * Hz) -
				(6 - A * (x * x + y * y + z * z)));
			difference = MAX(fabs(phiNext[IND(layerIndex, i, j)] - phiCurrent[IND(layerIndex, i, j)]), difference);
			phiCurrent[IND(layerIndex, i, j)] = phiNext[IND(layerIndex, i, j)];
		}
	}

	return difference;
}

double delta(double* phi, double Hx, double Hy, double Hz, long long int N) {
	double output = DBL_MIN;
	double x, y, z;


	for (long long int i = 0; i < N; i++) {
		z = z0 + i * Hz;
		for (long long int j = 0; j < N; j++) {
			y = y0 + j * Hy;
			for (long long int k = 0; k < N; k++) {
				x = x0 + k * Hx;
				output = MAX(phi[IND(i, j, k)] - (x * x + y * y + z * z), output);
			}
		}
	}

	return output;
}

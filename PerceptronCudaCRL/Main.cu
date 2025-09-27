// layer_count includes input and output layers
// for all layer besides input and output, last neuron of a layer considered as a bias
// before using export and import, make sure all arrays are copied to the host
// built for 3 output neuron, remember to change fitness count method if updated
// max threads per block limited to 1024

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cuda.h"

#include <ctime>
#include <stdio.h>
#include <cuda/atomic>
#include <curand_kernel.h>

const int AGENT_COUNT = 100; // number of agents
const int BATCH_SIZE = 1000; // sequence data is loaded by batches
const int Generations = 100; // number of cycles through all samples
float mutation_rate = 0.1f; // mutation rate of random weights
int save_leaders = 1; // top n agents are not affected by mutation
int max_threads = 1; // set automatically keep 1

const int sequence_length = 10000; // set data sequence legth in samples
const int validation_length = 2000; // last n samples used for validation
char data_path[] = "data_sequence.txt";

#include "Struct.cuh"
#include "Kernel.cuh"

int main()
{
	const int LayerCount = 7;
	const int InputCount = 10;
	int LayerNeuronCount[LayerCount] = { InputCount, 17, 17, 9, 9, 5, 3 };
	int LayerActivation[LayerCount] = { 0, 3, 1, 3, 1, 3, 0 };
	cudaError_t error;

	Genome agent[AGENT_COUNT];
	for (int i = 0; i < AGENT_COUNT; i++)
	{
		agent[i].cudaAllocate(LayerCount, LayerNeuronCount, LayerActivation);
	}
	for (int i = 0; i < LayerCount; i++)
	{
		if (LayerNeuronCount[i] > max_threads)
		{
			max_threads = LayerNeuronCount[i];
		}
	}
	if (max_threads > 1024) max_threads = 1024;
	Leaderboard leaderboard[AGENT_COUNT];
	float batch[BATCH_SIZE] = {};

	Genome* dev_a = nullptr;
	Leaderboard* dev_l = nullptr;
	float* dev_batch = nullptr;

	error = cudaMalloc((void**)&dev_a, AGENT_COUNT * sizeof(Genome));
	if (error != cudaSuccess) printf("cudaMalloc error: %s\n", cudaGetErrorString(error));
	error = cudaMalloc((void**)&dev_l, AGENT_COUNT * sizeof(Leaderboard));
	if (error != cudaSuccess) printf("cudaMalloc error: %s\n", cudaGetErrorString(error));
	error = cudaMalloc((void**)&dev_batch, BATCH_SIZE * sizeof(float));
	if (error != cudaSuccess) printf("cudaMalloc error: %s\n", cudaGetErrorString(error));
	error = cudaMemcpy(dev_a, &agent, AGENT_COUNT * sizeof(Genome), cudaMemcpyHostToDevice);
	if (error != cudaSuccess) printf("cudaMemcpy0 error: %s\n", cudaGetErrorString(error));

	InitWeights << < AGENT_COUNT, max_threads >> > (dev_a, (int)time(0));

	//Genome a1;
	//Genome a2;
	//a1 = agent[0];

	//a1.layer_neuron_count = (int*)malloc(sizeof(int) * agent[0].layer_count);
	//a1.layer_activation = (int*)malloc(sizeof(int) * agent[0].layer_count);
	//a1.layer_weight = (float*)malloc(sizeof(int) * agent[0].length_weight);
	//a1.layer_neuron = (float*)malloc(sizeof(int) * agent[0].length_neuron);
	//cudaMemcpy(a1.layer_neuron_count, agent[0].layer_neuron_count, agent[0].layer_count * sizeof(int), cudaMemcpyDeviceToHost);
	//cudaMemcpy(a1.layer_activation, agent[0].layer_activation, agent[0].layer_count * sizeof(int), cudaMemcpyDeviceToHost);
	//cudaMemcpy(a1.layer_weight, agent[0].layer_weight, agent[0].length_weight * sizeof(float), cudaMemcpyDeviceToHost);
	//cudaMemcpy(a1.layer_neuron, agent[0].layer_neuron, agent[0].length_neuron * sizeof(float), cudaMemcpyDeviceToHost);

	//ExportModel(&a1, "model_checkpoint");
	//ImportModel(&a2, "model_checkpoint");

	for (int g = 0; g < Generations; g++)
	{
		FILE* file_seq = fopen(data_path, "r");
		Leaderboard avg_score[AGENT_COUNT];
		Leaderboard val_score[AGENT_COUNT];
		for (int d = 0; d < (sequence_length - validation_length) / BATCH_SIZE; d++)
		{

			//printf("Checkpoint_1\n"); system("pause");

			char line[32];
			for (int i = 0; i < BATCH_SIZE; i++)
			{

				//printf("Checkpoint_2\n"); system("pause");

				fgets(line, sizeof(line), file_seq);
				sscanf(line, "%f", &batch[i]);

				//printf("%f\t", batch[i]);

			}

			error = cudaMemcpy(dev_batch, &batch, BATCH_SIZE * sizeof(float), cudaMemcpyHostToDevice);
			if (error != cudaSuccess) printf("cudaMemcpy1 error: %s\n", cudaGetErrorString(error));

			KernelRun << < AGENT_COUNT, max_threads >> > (dev_a, dev_batch);
			GetLeaderboard << < AGENT_COUNT, max_threads >> > (dev_a, dev_l);

			error = cudaMemcpy(leaderboard, dev_l, AGENT_COUNT * sizeof(Leaderboard), cudaMemcpyDeviceToHost);
			if (error != cudaSuccess) printf("cudaMemcpy2 error: %s\n", cudaGetErrorString(error));

			for (int i = 0; i < AGENT_COUNT; i++)
			{
				avg_score[i].id = leaderboard[i].id;
				avg_score[i].fitness += leaderboard[i].fitness;
			}
		}

		for (int d = 0; d < validation_length / BATCH_SIZE; d++)
		{
			char line[32];
			for (int i = 0; i < BATCH_SIZE; i++)
			{
				fgets(line, sizeof(line), file_seq);
				sscanf(line, "%f", &batch[i]);
			}

			error = cudaMemcpy(dev_batch, &batch, BATCH_SIZE * sizeof(float), cudaMemcpyHostToDevice);
			if (error != cudaSuccess) printf("cudaMemcpy3 error: %s\n", cudaGetErrorString(error));

			KernelRun << < AGENT_COUNT, max_threads >> > (dev_a, dev_batch);
			GetLeaderboard << < AGENT_COUNT, max_threads >> > (dev_a, dev_l);

			error = cudaMemcpy(leaderboard, dev_l, AGENT_COUNT * sizeof(Leaderboard), cudaMemcpyDeviceToHost);
			if (error != cudaSuccess) printf("cudaMemcpy4 error: %s\n", cudaGetErrorString(error));

			for (int i = 0; i < AGENT_COUNT; i++)
			{
				val_score[i].id = leaderboard[i].id;
				val_score[i].fitness += leaderboard[i].fitness;
			}
		}

		SortLeaderboard(avg_score);
		error = cudaMemcpy(dev_l, avg_score, AGENT_COUNT * sizeof(Leaderboard), cudaMemcpyHostToDevice);
		if (error != cudaSuccess) printf("cudaMemcpy5 error: %s\n", cudaGetErrorString(error));

		CrossingOver << < AGENT_COUNT, max_threads >> > (dev_a, dev_l, (int)time(0));
		MutateGenotype << < AGENT_COUNT, max_threads >> > (dev_a, dev_l, mutation_rate, save_leaders, (int)time(0));

		for (int i = 0; i < 10; i++)
		{
			printf("Gen: %d\tId: %d\tscore: %f\tvalidation: %f\n", g, avg_score[i].id, avg_score[i].fitness, val_score[avg_score[i].id].fitness);
		}
		printf("\n");

		fclose(file_seq);
	}

	cudaFree(dev_a);
	cudaFree(dev_l);
	cudaFree(dev_batch);

	return 0;
}

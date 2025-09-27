struct Genome {
	float fitness;
	int layer_count,
		length_neuron,
		length_weight;
	int* layer_neuron_count;
	int* layer_activation;
	float* layer_weight;
	float* layer_neuron;

	Genome()
	{
		fitness = 0;
		layer_count = 0;
		length_neuron = 0;
		length_weight = 0;
		layer_neuron_count = nullptr;
		layer_activation = nullptr;
		layer_weight = nullptr;
		layer_neuron = nullptr;
	}

	void cudaAllocate(int i_layer_count, int* i_layer_neuron_count, int* i_layer_activation) {
		fitness = 0;
		layer_count = i_layer_count;
		cudaError_t error;

		error = cudaMalloc(&layer_neuron_count, i_layer_count * sizeof(int));
		if (error != cudaSuccess) printf("cudaMalloc0 error: %s\n", cudaGetErrorString(error));

		error = cudaMalloc(&layer_activation, i_layer_count * sizeof(int));
		if (error != cudaSuccess) printf("cudaMalloc1 error: %s\n", cudaGetErrorString(error));

		cudaMemcpy(layer_neuron_count, i_layer_neuron_count, i_layer_count * sizeof(int), cudaMemcpyHostToDevice);
		cudaMemcpy(layer_activation, i_layer_activation, i_layer_count * sizeof(int), cudaMemcpyHostToDevice);

		length_neuron = 0;
		for (int i = 0; i < i_layer_count; i++)
		{
			length_neuron += i_layer_neuron_count[i];
		}
		length_weight = i_layer_neuron_count[i_layer_count - 2] * i_layer_neuron_count[i_layer_count - 1];
		for (int i = 0; i < i_layer_count - 2; i++)
		{
			length_weight += i_layer_neuron_count[i] * (i_layer_neuron_count[i + 1] - 1);
		}

		error = cudaMalloc(&layer_neuron, length_neuron * sizeof(float));
		if (error != cudaSuccess) printf("cudaMalloc3 error: %s\n", cudaGetErrorString(error));
		error = cudaMalloc(&layer_weight, length_weight * sizeof(float));
		if (error != cudaSuccess) printf("cudaMalloc4 error: %s\n", cudaGetErrorString(error));
	}

	~Genome() {
		cudaFree(layer_neuron);
		cudaFree(layer_weight);
		cudaFree(layer_activation);
		cudaFree(layer_neuron_count);
	}
};

struct Leaderboard {
	int id = 0;
	float fitness = 0;
};

int ExportModel(Genome* g, char* filename) {
	FILE* file = fopen(filename, "wb");
	if (!file) return -1;

	fwrite(&g->fitness, sizeof(float), 1, file);
	fwrite(&g->layer_count, sizeof(int), 1, file);
	fwrite(&g->length_neuron, sizeof(int), 1, file);
	fwrite(&g->length_weight, sizeof(int), 1, file);

	fwrite(g->layer_neuron_count, sizeof(int), g->layer_count, file);
	fwrite(g->layer_activation, sizeof(int), g->layer_count, file);
	fwrite(g->layer_weight, sizeof(float), g->length_weight, file);
	fwrite(g->layer_neuron, sizeof(float), g->length_neuron, file);

	fclose(file);
	return 0;
}

int ImportModel(Genome* g, char* filename) {
	FILE* file = fopen(filename, "rb");
	if (!file) return -1;

	fread(&g->fitness, sizeof(float), 1, file);
	fread(&g->layer_count, sizeof(int), 1, file);
	fread(&g->length_neuron, sizeof(int), 1, file);
	fread(&g->length_weight, sizeof(int), 1, file);

	g->layer_neuron_count = (int*)malloc(sizeof(int) * g->layer_count);
	g->layer_activation = (int*)malloc(sizeof(int) * g->layer_count);
	g->layer_weight = (float*)malloc(sizeof(float) * g->length_weight);
	g->layer_neuron = (float*)malloc(sizeof(float) * g->length_neuron);

	if (!g->layer_neuron_count || !g->layer_activation ||
		!g->layer_weight || !g->layer_neuron) {
		fclose(file);
		return -2;
	}

	fread(g->layer_neuron_count, sizeof(int), g->layer_count, file);
	fread(g->layer_activation, sizeof(int), g->layer_count, file);
	fread(g->layer_weight, sizeof(float), g->length_weight, file);
	fread(g->layer_neuron, sizeof(float), g->length_neuron, file);

	fclose(file);
	return 0;
}

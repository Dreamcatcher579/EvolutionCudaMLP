__device__ float Activate(float val, int func)
{
	float res;
	switch (func)
	{
	case 0: // Linear
		res = val;
		return res;
		break;
	case 1: // ReLU
		res = val > 0 ? val : 0;
		return res;
		break;
	case 2: // Sigmoid
		if (val > 25)
		{
			return 1;
		}
		else if (val < -25)
		{
			return 0;
		}
		else
		{
			res = 1 / (1 + exp(-val));
			return res;
		}
		break;
	case 3: // Tanh
		if (val > 25)
		{
			return 1;
		}
		else if (val < -25)
		{
			return -1;
		}
		else
		{
			res = (exp(2 * val) - 1) / (exp(2 * val) + 1);
			return res;
		}
		break;
	default:
		res = val;
		return res;
		break;
	}
}

__global__ void KernelRun(Genome* a, float* input)
{
	int bid = blockIdx.x;
	int tid = threadIdx.x;

	__shared__ float cost;
	__shared__ int layer_count,
		l0_count,
		l1_count,
		indent_n,
		indent_w;

	while (bid < AGENT_COUNT)
	{
		// reset fitness for each agent
		if (tid == 0)
		{
			a[bid].fitness = 0;
			cost = 0;
			layer_count = a[bid].layer_count;
			l0_count = 0;
			l1_count = 0;
			indent_n = 0;
			indent_w = 0;
		}
		__syncthreads();

		// run for whole batch and sum output to fitness
		for (int b = 0; b < BATCH_SIZE - l0_count - 1; b++)
		{
			// load inputs into network
			if (tid == 0) l0_count = a[bid].layer_neuron_count[0];
			__syncthreads();

			while (tid < l0_count)
			{
				a[bid].layer_neuron[tid] = Activate(input[b + tid], a[bid].layer_activation[0]);
				tid += blockDim.x;
			}
			tid = threadIdx.x;
			if (tid == 0) cost = input[b + l0_count];

			// count hidden layers
			for (int l = 0; l < layer_count - 2; l++)
			{
				if (tid == 0)
				{
					l0_count = a[bid].layer_neuron_count[l];
					l1_count = a[bid].layer_neuron_count[l + 1] - 1;
					indent_n += l0_count;
				}
				__syncthreads();

				while (tid < l1_count)
				{
					a[bid].layer_neuron[indent_n + tid] = 0;
					for (int n = 0; n < l0_count; n++) {
						atomicAdd(&a[bid].layer_neuron[indent_n + tid], a[bid].layer_neuron[indent_n - l0_count + n] * a[bid].layer_weight[indent_w + n * l1_count + tid]);
					}
					a[bid].layer_neuron[indent_n + tid] = Activate(a[bid].layer_neuron[indent_n + tid], a[bid].layer_activation[l + 1]);
					tid += blockDim.x;
				}
				tid = threadIdx.x;
				if (tid == 0) indent_w += l0_count * l1_count;
				__syncthreads();
			}

			// count output layer
			if (tid == 0)
			{
				l0_count = a[bid].layer_neuron_count[layer_count - 2];
				l1_count = a[bid].layer_neuron_count[layer_count - 1];
				indent_n += l0_count;
			}
			__syncthreads();

			while (tid < l1_count)
			{
				a[bid].layer_neuron[indent_n + tid] = 0;
				for (int n = 0; n < l0_count; n++) {
					atomicAdd(&a[bid].layer_neuron[indent_n + tid], a[bid].layer_neuron[indent_n - l0_count + n] * a[bid].layer_weight[indent_w + n * l1_count + tid]);
				}
				a[bid].layer_neuron[indent_n + tid] = Activate(a[bid].layer_neuron[indent_n + tid], a[bid].layer_activation[layer_count - 1]);
				tid += blockDim.x;
			}
			tid = threadIdx.x;
			__syncthreads();

			// count fitness and reset indent
			if (tid == 0)
			{
				if (a[bid].layer_neuron[indent_n] > a[bid].layer_neuron[indent_n + 1] && a[bid].layer_neuron[indent_n] > a[bid].layer_neuron[indent_n + 2])
				{
					a[bid].fitness += cost;
				}
				else if (a[bid].layer_neuron[indent_n + 2] > a[bid].layer_neuron[indent_n] && a[bid].layer_neuron[indent_n + 2] > a[bid].layer_neuron[indent_n + 1])
				{
					a[bid].fitness -= cost;
				}
				indent_n = 0;
				indent_w = 0;
			}
			__syncthreads();
		}
		tid = threadIdx.x;
		bid += gridDim.x;
	}
}

__global__ void CrossingOver(Genome* a, Leaderboard* leaderboard, int seed = 1)
{
	int bid = blockIdx.x;
	int tid = threadIdx.x;

	__shared__ int len;
	__shared__ int c1;
	__shared__ int c2;
	__shared__ int p1;
	__shared__ int p2;
	__shared__ int child;
	__shared__ float* weightm;

	curandState state;
	curand_init(seed + bid, tid, 0, &state);

	while (bid < AGENT_COUNT / 2)
	{
		if (tid == 0)
		{
			len = a[bid].length_weight;
			p1 = leaderboard[bid].id;
			p2 = (int)((AGENT_COUNT - 1) * curand_uniform(&state));
			child = leaderboard[AGENT_COUNT - 1 - bid].id;
			c1 = (int)((len - 1) * curand_uniform(&state));
			c2 = (int)((len - 1) * curand_uniform(&state));
			weightm = new float[len];
		}
		__syncthreads();

		if (c1 < c2) {
			while (tid < len)
			{
				if (tid >= c1 && tid < c2)
				{
					weightm[tid] = a[p1].layer_weight[tid];
				}
				else
				{
					weightm[tid] = a[p2].layer_weight[tid];
				}
				tid += blockDim.x;
			}
		}
		else {
			while (tid < len)
			{
				if (tid >= c1 || tid < c2)
				{
					weightm[tid] = a[p1].layer_weight[tid];
				}
				else
				{
					weightm[tid] = a[p2].layer_weight[tid];
				}
				tid += blockDim.x;
			}
		}
		tid = threadIdx.x;
		__syncthreads();

		while (tid < len)
		{
			a[child].layer_weight[tid] = weightm[tid];
			tid += blockDim.x;
		}
		tid = threadIdx.x;
		__syncthreads();

		if (threadIdx.x == 0) {
			delete[] weightm;
		}
		__syncthreads();
		bid += gridDim.x;
	}
}

__global__ void MutateGenotype(Genome* a, Leaderboard* leaderboard, float rate = 0.1, int save = 0, int seed = 1)
{
	int bid = blockIdx.x;
	int tid = threadIdx.x;

	__shared__ int id;

	curandState state;
	curand_init(seed + bid, tid, 0, &state);

	while (bid < AGENT_COUNT)
	{
		if (bid >= save)
		{
			if(tid == 0)
			{
				id = leaderboard[bid].id;
			}
			__syncthreads();

			while (tid < a[bid].length_weight)
			{
				if (curand_uniform(&state) < rate)
				{
					a[id].layer_weight[tid] += curand_uniform(&state) * 2 - 1;
				}
				tid += blockDim.x;
			}
		}
		tid = threadIdx.x;
		bid += gridDim.x;
	}
}

__global__ void InitWeights(Genome* a, int seed = 1)
{
	int bid = blockIdx.x;
	int tid = threadIdx.x;

	curandState state;
	curand_init(seed + bid, tid, 0, &state);

	while (bid < AGENT_COUNT)
	{
		while (tid < a[bid].length_weight)
		{
			a[bid].layer_weight[tid] = curand_uniform(&state) * 2 - 1;
			tid += blockDim.x;
		}
		tid = threadIdx.x;
		bid += gridDim.x;
	}
}

__global__ void LoadSet(Genome* a, float* input)
{
	int bid = blockIdx.x;
	int tid = threadIdx.x;

	while (bid < AGENT_COUNT)
	{
		while (tid < a[bid].length_neuron)
		{
			a[bid].layer_neuron[tid] = 0;
			if (tid < a[bid].layer_neuron_count[0])
			{
				a[bid].layer_neuron[tid] = input[tid];
			}
			tid += blockDim.x;
		}
		tid = threadIdx.x;
		bid += gridDim.x;
	}
}

__global__ void GetLeaderboard(Genome* a, Leaderboard* leaderboard)
{
	int bid = blockIdx.x;

	while (bid < AGENT_COUNT)
	{
		leaderboard[bid].id = bid;
		leaderboard[bid].fitness = a[bid].fitness;
		bid += gridDim.x;
	}
}

void SortLeaderboard(Leaderboard* a)
{
	int temp;
	Leaderboard l;
	for (int i = 0; i < AGENT_COUNT; i++)
	{
		temp = i;
		for (int j = i; j < AGENT_COUNT; j++)
		{
			if (a[j].fitness > a[temp].fitness)
			{
				temp = j;
			}
		}
		l = a[i];
		a[i] = a[temp];
		a[temp] = l;
	}
}

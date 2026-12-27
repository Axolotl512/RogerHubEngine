/* 
    RogerHubEngine
    *****************
    *Emotion Corp ;)*
    *****************
    Copyright 2025-2026 Emotion Corp.
*/

using MemoryPack;
using RogerHubEngine.Client;
using RogerHubEngine.Engine.RogerCore.Utils;
using RogerHubEngine.Engine.UI;
using System.Diagnostics.CodeAnalysis;
using static RogerHubEngine.Engine.UI.CUI;

namespace RogerHubEngine.Engine.RogerCore
{
    /// <summary>
    /// Main Neural Network class
    /// </summary>
    //[MemoryPackable] --------------------------------------------------------<<<< SEED: Конструктор ругается на класс Parameters, исправь пж я хз как
    public partial class NeuralNetwork(Parameters param) : IDisposable, ICloneable
    {
        /// <summary>
        /// Neural Network Parameters
        /// </summary>
        public Parameters Parameters { get; init; } = param;

        /// <summary>
        /// Flag indicating whether Roger has been created
        /// </summary>
        public bool rogerIsCreated = false;

        /// <summary>
        /// An array containing training data
        /// </summary>
        public float[,]? educationArray;

        /// <summary>
        /// Array of input neurons
        /// </summary>
        public float[]? InputNeurons;

        /// <summary>
        /// Array of middle neurons
        /// </summary>
        public float[,]? MiddleNeurons;

        /// <summary>
        /// Array of output neurons
        /// </summary>
        public float[]? OutputNeurons;

        /// <summary>
        /// Array of input weights (I->M)
        /// </summary>
        public float[,]? InputWeights;

        /// <summary>
        /// Array of middle weights (M->M)
        /// </summary>
        public float[][,]? MiddleWeights;

        /// <summary>
        /// Array of output weights (M->O)
        /// </summary>
        public float[,]? OutputWeights;

        /// <summary>
        /// Array of middle biases
        /// </summary>
        public float[,]? MiddleBias;

        /// <summary>
        /// Array of output biases
        /// </summary>
        public float[]? OutputBias;

        private float[,]? dropOutMask;

        /// <summary>
        /// Creates a neural network based on the object's parameters.
        /// </summary>
        /// <param name="inputLength">Count of Input neurons</param>
        /// <param name="outputLength">Count of Output neurons</param>
        /// <exception cref="ArgumentOutOfRangeException">Exception during validation of Parameters data</exception>
        public void Create(int inputLength, int outputLength)
        {
            int middleLayers        = Parameters.layers - 2; // hidden layers between input and output
            int middleCount         = Parameters.middleNeuronsCount;

            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputLength);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputLength);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(middleCount);
            ArgumentOutOfRangeException.ThrowIfLessThan(middleLayers, 1);

            // Neurons
            InputNeurons            = new float[inputLength];
            MiddleNeurons           = new float[middleLayers, middleCount];
            OutputNeurons           = new float[outputLength];

            // Weights
            InputWeights            = new float[inputLength, middleCount];
            OutputWeights           = new float[middleCount, outputLength];
            MiddleWeights           = new float[middleLayers - 1][,];

            Initialization.CreateMiddleWeights(MiddleWeights, middleCount);

            // Biases
            MiddleBias              = new float[middleLayers, middleCount];
            OutputBias              = new float[outputLength];

            //DropOut
            dropOutMask             = new float[middleLayers, middleCount];
        }

        /// <summary>
        /// DropOut Mask
        /// </summary>
        public float[,] DropOutMask
        {
            get
            {
                return dropOutMask;
            }
        }

        /// <summary>
        /// Generate new DropOut mask
        /// </summary>
        public void GenerateDropOut()
        {
            if (_disposed) throw new NullReferenceException();

            dropOutMask = DropOut.GenerateDropOutTable(dropOutMask.GetLength(0), dropOutMask.GetLength(1), Parameters.DropOutPercent);
        }

        /// <summary>
        /// Sum weights (I->M)
        /// </summary>
        /// <param name="oldWeights">Input weights</param>
        /// <param name="oldNeurons">Input neurons</param>
        /// <param name="newNeurons">Middle neurons</param>
        /// <param name="biases">Middle biases</param>
        public void SumWeights(float[,] oldWeights, float[] oldNeurons, float[,] newNeurons, float[,] biases)
        {
            for (int i = 0; i < newNeurons.GetLength(1); i++)
            {
                float temp = 0;
                for (int j = 0; j < oldNeurons.Length; j++)
                    temp += oldWeights[j, i] * oldNeurons[j];
                temp += biases[0, i];
                newNeurons[0, i] = ActivationFunc.ApplyFunction(temp, Parameters.activationType);
            }
        }

        /// <summary>
        /// Sum weights (M->M)
        /// </summary>
        /// <param name="oldWeights">Middle weights</param>
        /// <param name="neurons">Middle neurons</param>
        /// <param name="biases">Middle biases</param>
        /// <param name="layer">Layer</param>
        public void SumWeights(float[,] oldWeights, float[,] neurons, float[,] biases, uint layer)
        {
            for (int i = 0; i < neurons.GetLength(1); i++)
            {
                float temp = 0;
                for (int j = 0; j < neurons.GetLength(1); j++)
                    temp += oldWeights[j, i] * neurons[layer, j];
                temp += biases[layer + 1, i];
                neurons[layer + 1, i] = ActivationFunc.ApplyFunction(temp, Parameters.activationType);
            }
        }

        /// <summary>
        /// Sum weights (M->O)
        /// </summary>
        /// <param name="oldWeights">Middle weights</param>
        /// <param name="oldNeurons">Middle neurons</param>
        /// <param name="newNeurons">Output neurons</param>
        /// <param name="biases">Output biases</param>
        public void SumWeights(float[,] oldWeights, float[,] oldNeurons, float[] newNeurons, float[] biases)
        {
            for (int i = 0; i < newNeurons.GetLength(0); i++)
            {
                float temp = 0;
                for (int j = 0; j < oldNeurons.GetLength(1); j++)
                    temp += oldWeights[j, i] * oldNeurons[oldNeurons.GetLength(0) - 1, j];
                temp += biases[i];
                newNeurons[i] = ActivationFunc.ApplyFunction(temp, Parameters.activationType);
            }
        }

        /// <summary>
        /// Write array to input neurons
        /// </summary>
        /// <param name="data">Data.</param>
        public void WriteToNN(float[] data)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (InputNeurons != null && InputNeurons.Length == data.Length)
                for (int i = 0; i < InputNeurons.Length; i++)
                    InputNeurons[i] = data[i];
            else
                Send("NeuralNetwork.WriteToNN>The size of the neuron array and the data array do not match, it is impossible to write data", MessageType.error);
        }

        /// <summary>
        /// Forward propagation algorithm
        /// </summary>
        /// <param name="input">User input</param>
        public void ForwardPropagation(float[] input)
        {
            if (!Initialized) return;

            WriteToNN(input);

            SumWeights(InputWeights, InputNeurons, MiddleNeurons, MiddleBias);

            for (uint l = 0; l < MiddleWeights.Length; l++)
                SumWeights(MiddleWeights[l], MiddleNeurons, MiddleBias, l);

            SumWeights(OutputWeights, MiddleNeurons, OutputNeurons, OutputBias);
        }

        /// <summary>
        /// Forward propagation algorithm with dropout
        /// </summary>
        /// <param name="input">User input</param>
        /// <param name="dropOutMatrix">DropOut Matrix</param>
        public void ForwardPropagation(float[] input, float[,] dropOutMatrix)
        {
            if (!Initialized) return;

            WriteToNN(input);

            SumWeights(InputWeights, InputNeurons, MiddleNeurons, MiddleBias);
            for (int i = 0; i < MiddleNeurons.GetLength(1); i++)
                MiddleNeurons[0, i] *= dropOutMatrix[0, i];

            for (uint l = 0; l < MiddleWeights.Length; l++)
            {
                SumWeights(MiddleWeights[l], MiddleNeurons, MiddleBias, l);
                for (int j = 0; j < MiddleNeurons.GetLength(1); j++)
                    MiddleNeurons[l + 1, j] *= dropOutMatrix[l + 1, j];
            }

            SumWeights(OutputWeights, MiddleNeurons, OutputNeurons, OutputBias);
        }

        /// <summary>
        /// Checks whether the neural network's core variables have been created.
        /// </summary>
        /// <returns>If neural network isn't null, returns true</returns>
        [MemberNotNullWhen(true, nameof(MiddleBias), nameof(OutputBias),
                              nameof(InputWeights), nameof(OutputWeights),
                              nameof(MiddleWeights), nameof(InputNeurons),
                              nameof(OutputNeurons), nameof(MiddleNeurons))]
        public bool Initialized
        {
            get
            {
                return MiddleBias != null
                    && OutputBias != null
                    && InputWeights != null
                    && OutputWeights != null
                    && MiddleWeights != null
                    && InputNeurons != null
                    && OutputNeurons != null
                    && MiddleNeurons != null
                    && !IsDisposed;
            }
        }

        /// <summary>
        /// Destroys all neural network data from memory and returns resources to the system
        /// </summary>
        public static void UnloadNeuralNetwork() => GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);

        #region DisposeSupport

        private bool _disposed;

        /// <summary>
        /// Neural network disposed?
        /// </summary>
        public bool IsDisposed => _disposed;

        /// <summary>
        /// Dispose Neural Network
        /// </summary>
        public void Dispose()
        {
            if (IsDisposed) return;

            _disposed = true;

            GC.SuppressFinalize(this);
            educationArray = null;
        }
        #endregion
        #region CloneableSupport
        /// <summary>
        /// Creates an exact clone of the weights of this neural network
        /// </summary>
        /// <returns>Deep copy</returns>
        public object Clone()
        {
            if (!Initialized) throw new NullReferenceException();

            NeuralNetwork clone = new(Parameters);
            clone.Create(InputNeurons.Length, OutputNeurons.Length);

            for (int inputNeuron = 0; inputNeuron < InputNeurons.Length; inputNeuron++)
                for (int middleNeuron = 0; middleNeuron < MiddleNeurons.GetLength(1); middleNeuron++)
                    clone.InputWeights![inputNeuron, middleNeuron] = InputWeights[inputNeuron, middleNeuron];

            for (int layer = 0; layer < MiddleWeights.Length; layer++)
                for (int middleNeuron = 0; middleNeuron < MiddleNeurons.GetLength(1); middleNeuron++)
                    for (int middleNeuron2 = 0; middleNeuron2 < MiddleNeurons.GetLength(1); middleNeuron2++)
                        clone.MiddleWeights![layer][middleNeuron, middleNeuron2] = MiddleWeights[layer][middleNeuron, middleNeuron2];

            for (int middleNeuron = 0; middleNeuron < MiddleNeurons.GetLength(0); middleNeuron++)
                for (int outputNeuron = 0; outputNeuron < OutputNeurons.Length; outputNeuron++)
                    clone.OutputWeights![middleNeuron, outputNeuron] = OutputWeights[middleNeuron, outputNeuron];

            for (int middleNeuron = 0; middleNeuron < MiddleBias.GetLength(0); middleNeuron++)
                for (int middleNeuron2 = 0; middleNeuron2 < MiddleBias.GetLength(1); middleNeuron2++)
                    clone.MiddleBias![middleNeuron, middleNeuron2] = MiddleBias[middleNeuron, middleNeuron2];

            for (int outputNeuron = 0; outputNeuron < OutputNeurons.Length; outputNeuron++)
                clone.OutputBias![outputNeuron] = OutputBias[outputNeuron];

            return clone;
        }
        #endregion
    }
}

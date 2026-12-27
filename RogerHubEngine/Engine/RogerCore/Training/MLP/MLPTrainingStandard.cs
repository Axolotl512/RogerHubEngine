/*
    RogerHubEngine
    *****************
    *Emotion Corp ;)
    *****************
    Copyright 2025-2026 Emotion Corp.
*/

namespace RogerHubEngine.Engine.RogerCore.Training.MLP
{
    internal class MLPTrainingStandard : MLPTrainingMethod
    {
        int inputNeuronsCount;
        int middleNeuronsCount;
        int middleLayerCount;
        int outputNeuronsCount;

        bool hasMiddleLayers;

        public override void Initialization()
        {
            base.Initialization();

            inputNeuronsCount = NN.InputNeurons!.Length;
            middleLayerCount = NN.MiddleNeurons!.GetLength(0);
            middleNeuronsCount = NN.MiddleNeurons!.GetLength(1);
            outputNeuronsCount = NN.OutputNeurons!.Length;

            hasMiddleLayers = middleLayerCount > 1;
        }

        public override void PreStep()
        {
            NN.GenerateDropOut();
        }

        public override void Step(float[] input, float[] output, float[] target)
        {
            if (!Initialized) return;

            float[] errorOut = new float[outputNeuronsCount];
            float[] deltaOut = new float[outputNeuronsCount];

            float[,] errorMid = new float[middleLayerCount, middleNeuronsCount];
            float[,] deltaMid = new float[middleLayerCount, middleNeuronsCount];

            NeuralNetwork oldNeuralNetworkWeights = (NeuralNetwork)NN.Clone();

            RogerCore.Initialization.CreateMiddleWeights(oldNeuralNetworkWeights.MiddleWeights, middleNeuronsCount);

            int lastMiddleWeights = middleLayerCount - 1;
            int penultimateLayer = lastMiddleWeights - 1;

            Array.Clear(errorMid);

            // saving the state of a neural network
            for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
                for (int outputNeuron = 0; outputNeuron < outputNeuronsCount; outputNeuron++)
                    oldNeuralNetworkWeights.OutputWeights[middleNeuron, outputNeuron] =
                        NN.OutputWeights[middleNeuron, outputNeuron];

            for (int layer = 0; layer < NN.MiddleWeights.Length; layer++)
                for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
                    for (int middleNeuron2 = 0; middleNeuron2 < middleNeuronsCount; middleNeuron2++)
                        oldNeuralNetworkWeights.MiddleWeights[layer][middleNeuron, middleNeuron2] =
                            NN.MiddleWeights[layer][middleNeuron, middleNeuron2];

            // output
            for (int outputNeuron = 0; outputNeuron < outputNeuronsCount; outputNeuron++)
            {
                errorOut[outputNeuron] = NN.OutputNeurons[outputNeuron] - target[outputNeuron];
                deltaOut[outputNeuron] = errorOut[outputNeuron]
                    * ActivationFunc.Derivative(NN.OutputNeurons[outputNeuron], NN.Parameters.activationType);

                for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
                    NN.OutputWeights[middleNeuron, outputNeuron] -= NN.MiddleNeurons[lastMiddleWeights, middleNeuron]
                        * deltaOut[outputNeuron]
                        * NN.Parameters.learningRate;

                NN.OutputBias[outputNeuron] -= deltaOut[outputNeuron] * NN.Parameters.learningRate;
            }

            // last middle layer
            for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
            {
                for (int outputNeuron = 0; outputNeuron < outputNeuronsCount; outputNeuron++)
                    errorMid[lastMiddleWeights, middleNeuron] += deltaOut[outputNeuron] * oldNeuralNetworkWeights.OutputWeights[middleNeuron, outputNeuron];

                deltaMid[lastMiddleWeights, middleNeuron] = errorMid[lastMiddleWeights, middleNeuron]
                    * ActivationFunc.Derivative(NN.MiddleNeurons[lastMiddleWeights, middleNeuron], NN.Parameters.activationType)
                    * NN.DropOutMask[lastMiddleWeights, middleNeuron];

                if (hasMiddleLayers)
                    for (int middleNeuron2 = 0; middleNeuron2 < middleNeuronsCount; middleNeuron2++)
                        NN.MiddleWeights[penultimateLayer][middleNeuron2, middleNeuron] -= NN.MiddleNeurons[penultimateLayer, middleNeuron2]
                            * deltaMid[lastMiddleWeights, middleNeuron]
                            * NN.Parameters.learningRate;
                else
                    for (int inputNeuron = 0; inputNeuron < inputNeuronsCount; inputNeuron++)
                        NN.InputWeights[inputNeuron, middleNeuron] -= input[inputNeuron]
                            * deltaMid[0, middleNeuron]
                            * NN.Parameters.learningRate;

                NN.MiddleBias[lastMiddleWeights, middleNeuron] -= deltaMid[lastMiddleWeights, middleNeuron]
                    * NN.Parameters.learningRate;
            }

            // middle layers
            for (int layer = lastMiddleWeights - 1; layer >= 0; layer--)
                for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
                {
                    int oldLayer = layer + 1;
                    int nextLayer = layer - 1;

                    for (int middleNeuron2 = 0; middleNeuron2 < middleNeuronsCount; middleNeuron2++)
                        errorMid[layer, middleNeuron] += deltaMid[oldLayer, middleNeuron2]
                            * oldNeuralNetworkWeights.MiddleWeights[layer][middleNeuron, middleNeuron2];

                    deltaMid[layer, middleNeuron] = errorMid[layer, middleNeuron]
                        * ActivationFunc.Derivative(NN.MiddleNeurons[layer, middleNeuron], NN.Parameters.activationType)
                        * NN.DropOutMask[layer, middleNeuron];

                    if (layer > 0)
                        for (int middleNeuron2 = 0; middleNeuron2 < middleNeuronsCount; middleNeuron2++)
                            NN.MiddleWeights[nextLayer][middleNeuron2, middleNeuron] -= NN.MiddleNeurons[nextLayer, middleNeuron2]
                                * deltaMid[layer, middleNeuron]
                                * NN.Parameters.learningRate;

                    NN.MiddleBias[layer, middleNeuron] -= deltaMid[layer, middleNeuron]
                        * NN.Parameters.learningRate;
                }

            // input layer
            if (hasMiddleLayers)
                for (int inputNeuron = 0; inputNeuron < inputNeuronsCount; inputNeuron++)
                    for (int middleNeuron = 0; middleNeuron < middleNeuronsCount; middleNeuron++)
                        NN.InputWeights[inputNeuron, middleNeuron] -= input[inputNeuron]
                            * deltaMid[0, middleNeuron]
                            * NN.Parameters.learningRate;
        }

        public override void PostStep()
        {

        }
    }
}

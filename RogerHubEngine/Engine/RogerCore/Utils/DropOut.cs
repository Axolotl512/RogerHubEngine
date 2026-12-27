using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace RogerHubEngine.Engine.RogerCore.Utils
{
    internal class DropOut
    {

        /// <summary>
        /// Generates a DropOut table
        /// </summary>
        /// <returns></returns>
        public static float[,] GenerateDropOutTable(int width, int height, byte percent)
        {
            float[,] masks = new float[width, height];

            float keepProb = 1.00f - percent * 0.01f;

            if (percent == 0)
            {
                for (int i = 0; i < masks.GetLength(0); i++)
                    for (int j = 0; j < masks.GetLength(1); j++)
                        masks[i, j] = 1.0f;
                return masks;
            }
            else
                for (int i = 0; i < masks.GetLength(0); i++)
                    for (int j = 0; j < masks.GetLength(1); j++)
                        if (MathHelper.rand.NextDouble() < percent / 100.0)
                            masks[i, j] = 0;
                        else
                            masks[i, j] = 1.0f / keepProb;
            return masks;
        }
    }
}

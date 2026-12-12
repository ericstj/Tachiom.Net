using System.Numerics;

namespace TachiomNet;

// rand 0.8's StdRng: PCG-expanded seed, ChaCha12 words and integer/slice sampling.
// Keeping the training stream local avoids depending on System.Random's algorithm.
internal sealed class TrainingRandom
{
    private readonly uint[] _state = new uint[16];
    private readonly uint[] _block = new uint[16];
    private int _position = 16;

    internal TrainingRandom(ulong seed)
    {
        _state[0] = 0x61707865;
        _state[1] = 0x3320646e;
        _state[2] = 0x79622d32;
        _state[3] = 0x6b206574;
        for (int i = 4; i < 12; i++)
        {
            seed = unchecked(seed * 6364136223846793005ul + 11634580027462260723ul);
            uint x = (uint)(((seed >> 18) ^ seed) >> 27);
            _state[i] = BitOperations.RotateRight(x, (int)(seed >> 59));
        }
    }

    private uint NextWord()
    {
        if (_position == 16)
        {
            _state.CopyTo(_block, 0);
            for (int round = 0; round < 6; round++)
            {
                Quarter(0, 4, 8, 12);
                Quarter(1, 5, 9, 13);
                Quarter(2, 6, 10, 14);
                Quarter(3, 7, 11, 15);
                Quarter(0, 5, 10, 15);
                Quarter(1, 6, 11, 12);
                Quarter(2, 7, 8, 13);
                Quarter(3, 4, 9, 14);
            }
            for (int i = 0; i < 16; i++)
            {
                _block[i] = unchecked(_block[i] + _state[i]);
            }
            _state[12] = unchecked(_state[12] + 1);
            if (_state[12] == 0)
            {
                _state[13] = unchecked(_state[13] + 1);
            }
            _position = 0;
        }
        return _block[_position++];
    }

    private void Quarter(int a, int b, int c, int d)
    {
        _block[a] = unchecked(_block[a] + _block[b]);
        _block[d] = BitOperations.RotateLeft(_block[d] ^ _block[a], 16);
        _block[c] = unchecked(_block[c] + _block[d]);
        _block[b] = BitOperations.RotateLeft(_block[b] ^ _block[c], 12);
        _block[a] = unchecked(_block[a] + _block[b]);
        _block[d] = BitOperations.RotateLeft(_block[d] ^ _block[a], 8);
        _block[c] = unchecked(_block[c] + _block[d]);
        _block[b] = BitOperations.RotateLeft(_block[b] ^ _block[c], 7);
    }

    internal float NextSingle() => (NextWord() >> 8) * (1f / 16777216);

    internal double NextDouble()
    {
        ulong value = NextWord() | ((ulong)NextWord() << 32);
        return (value >> 11) * (1.0 / 9007199254740992);
    }

    private int Index(int low, int high)
    {
        uint range = (uint)(high - low);
        uint zone = unchecked((range << BitOperations.LeadingZeroCount(range)) - 1);
        return low + Bounded(range, zone);
    }

    private int Bounded(uint range, uint zone)
    {
        while (true)
        {
            ulong product = (ulong)NextWord() * range;
            if ((uint)product <= zone)
            {
                return (int)(product >> 32);
            }
        }
    }

    internal void Shuffle(int[] values)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = Index(0, i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    internal int[] Sample(int length, int amount)
    {
        float factor = length < 500_000 ? 1.6f : 8f / 45;
        float offset = length < 500_000 ? 10 : 70f / 9;
        bool inplace = amount < 163
            ? amount > 11 && length < (offset + factor * amount) * amount
            : length < (length < 500_000 ? 270f : 330f / 9) * amount;
        if (inplace)
        {
            int[] values = Enumerable.Range(0, length).ToArray();
            for (int i = 0; i < amount; i++)
            {
                int j = Index(i, length);
                (values[i], values[j]) = (values[j], values[i]);
            }
            Array.Resize(ref values, amount);
            return values;
        }
        if (amount < 163)
        {
            List<int> values = new(amount);
            bool shuffled = amount < 50;
            for (int j = length - amount; j < length; j++)
            {
                int candidate = Index(0, j + 1);
                int position = values.IndexOf(candidate);
                if (position >= 0)
                {
                    if (shuffled)
                    {
                        values.Insert(position, j);
                    }
                    else
                    {
                        values.Add(j);
                    }
                }
                else
                {
                    values.Add(candidate);
                }
            }
            int[] result = values.ToArray();
            if (!shuffled)
            {
                Shuffle(result);
            }
            return result;
        }
        HashSet<int> seen = [];
        int[] selected = new int[amount];
        uint range = (uint)length;
        uint zone = uint.MaxValue - unchecked((0u - range) % range);
        for (int i = 0; i < amount; i++)
        {
            int candidate;
            do
            {
                candidate = Bounded(range, zone);
            } while (!seen.Add(candidate));
            selected[i] = candidate;
        }
        return selected;
    }
}

"""Frozen guards from the initial H200 calibration shard. Do not tune on evaluation rows."""
CALIBRATION = "bf4127cf853f8cf3a6ca2942804f110130797d76ccb8f6a608a2643bac537547"
LIVE_CALIBRATION = "6b24cb4c11d55b495f7961931410522c5ebf9b691d7978c54708f04aa26bd8b5"


def graph(g,t,d,n,k):
    if g <= 197:
        if k % 128 == 0:
            if g <= 45:
                if t <= 3:
                    return "cp", 1
                return "cp", 8
            if t <= 8:
                if g * t <= 917:
                    if t % 8 <= 1:
                        return "cp", 4
                    return "cp", 1
                return "cp", 2
            if ((g + 65) // 66) * ((t + 1) // 2) <= 36:
                if g <= 99:
                    if ((g + 65) // 66) * ((t + 1) // 2) <= 31:
                        return "cp", 4
                    return "cp", 8
                if g % 132 <= 28:
                    return "cp", 4
                return "cp", 2
            if (g * 4) % 132 <= 76:
                if g % 132 <= 2:
                    return "cp", 4
                return "cp", 8
            return "cp", 4
        if t <= 3:
            if t * d <= 192:
                return "cp", 1
            return "tma2", 1
        if d <= 64:
            if g * d <= 3888:
                if t * d <= 1792:
                    return "cp", 8
                return "tma2", 8
            if t * d <= 1584:
                if t <= 9:
                    return "cp", 1
                if t % 8 <= 3:
                    return "tma2", 4
                return "cp", 4
            return "tma2", 8
        if (g * 4) % 132 <= 72:
            if g <= 16:
                return "tma3", 8
            if t <= 12:
                return "tma2", 4
            if (g * 4) % 132 <= 0:
                return "tma2", 4
            return "tma2", 8
        if g <= 32:
            if t <= 28:
                return "tma3", 4
            return "tma2", 8
        if g % 132 <= 98:
            return "tma2", 4
        return "tma2", 2
    if t * d <= 3456:
        if ((g + 131) // 132) * t <= 150:
            if g <= 198:
                return "tma2", 2
            return "cp", 1
        return "cp", 4
    if k % 128 == 0:
        if t % 8 <= 0:
            return "cp", 1
        if g % 264 <= 198:
            return "cp", 4
        return "cp", 8
    if g % 132 <= 0:
        return "tma2", 1
    if g % 132 <= 104:
        if (g * 4) % 132 <= 20:
            return "tma2", 8
        return "tma2", 4
    return "tma2", 1


def live(g,t,d,n,k):
    if t <= 18:
        if t <= 17:
            if g <= 5:
                if t <= 8:
                    return "cp", 1
                return "cp", 8
            return "cp", 1
        return "tma2", 2
    if k % 128 == 0:
        if g <= 85:
            if (g * 4) % 132 <= 0:
                return "cp", 4
            if (g * 4) % 132 <= 120:
                return "cp", 8
            return "cp", 4
        if g % 264 <= 0:
            return "cp", 1
        if g % 264 <= 228:
            return "cp", 4
        return "cp", 1
    if g * d <= 4352:
        if g <= 94:
            return "cp", 8
        return "cp", 4
    if (g * 4) % 132 <= 64:
        if g % 132 <= 0:
            return "tma2", 1
        return "tma2", 8
    if g % 132 <= 98:
        return "tma2", 4
    return "tma2", 2

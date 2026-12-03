---
slug: api-reference/java-api-com-nvidia-cuvs-bbqquantizer
---

# BbqQuantizer

_Java package: `com.nvidia.cuvs`_

```java
public final class BbqQuantizer
```

Caller-owned tensors describing one encoded BBQ dataset representation.

The index stores views over these matrices rather than copying them, so they must stay open
for as long as any index built from them is in use.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:15`_

## Public and Protected Members

### getCodes

```java
public CuVSMatrix getCodes()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:65`_

### getLowerIntervals

```java
public CuVSMatrix getLowerIntervals()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:69`_

### getUpperIntervals

```java
public CuVSMatrix getUpperIntervals()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:73`_

### getAdditionalCorrections

```java
public CuVSMatrix getAdditionalCorrections()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:77`_

### getQuantizedComponentSums

```java
public CuVSMatrix getQuantizedComponentSums()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:81`_

### getCentroid

```java
public CuVSMatrix getCentroid()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:85`_

### getDequantDelta

```java
public CuVSMatrix getDequantDelta()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:89`_

### getDequantSumDelta

```java
public CuVSMatrix getDequantSumDelta()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:93`_

### getRowNorm

```java
public CuVSMatrix getRowNorm()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:97`_

### getLayout

```java
public CodeLayout getLayout()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:101`_

### getMetric

```java
public CagraIndexParams.CuvsDistanceType getMetric()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:105`_

### getCentroidNormSq

```java
public float getCentroidNormSq()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:109`_

## BbqQuantizer.CodeLayout

```java
public enum CodeLayout
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:16`_

**Constants**

| Name | Description |
| --- | --- |
| `PACKED_1B(0)` |  |
| `TRANSPOSED_2B(1)` |  |
| `TRANSPOSED_4B(2)` |  |
| `PACKED_4B(3)` |  |
| `PACKED_7B(4)` |  |
| `PACKED_8B(5)` |  |

### value

```java
public final int value
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:24`_

## BbqQuantizer.Builder

```java
public static final class Builder
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:113`_

### withCodes

```java
public Builder withCodes(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:127`_

### withLowerIntervals

```java
public Builder withLowerIntervals(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:132`_

### withUpperIntervals

```java
public Builder withUpperIntervals(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:137`_

### withAdditionalCorrections

```java
public Builder withAdditionalCorrections(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:142`_

### withQuantizedComponentSums

```java
public Builder withQuantizedComponentSums(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:147`_

### withCentroid

```java
public Builder withCentroid(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:152`_

### withDequantDelta

```java
public Builder withDequantDelta(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:157`_

### withDequantSumDelta

```java
public Builder withDequantSumDelta(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:162`_

### withRowNorm

```java
public Builder withRowNorm(CuVSMatrix value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:167`_

### withLayout

```java
public Builder withLayout(CodeLayout value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:172`_

### withMetric

```java
public Builder withMetric(CagraIndexParams.CuvsDistanceType value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:177`_

### withCentroidNormSq

```java
public Builder withCentroidNormSq(float value)
```

Sets the squared L2 norm of the centroid. Required: there is no meaningful default, and
leaving it at zero skews inner-product and cosine distances without reporting an error.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:186`_

### build

```java
public BbqQuantizer build()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BbqQuantizer.java:191`_

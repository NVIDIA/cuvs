---
slug: api-reference/java-api-com-nvidia-cuvs-cagramergeparams
---

# CagraMergeParams

_Java package: `com.nvidia.cuvs`_

```java
public class CagraMergeParams
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:7`_

## Public and Protected Members

### getOutputIndexParams

```java
public CagraIndexParams getOutputIndexParams()
```

Gets the index parameters for the output index.

**Returns**

Index parameters to use for the output index

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:28`_

### getStrategy

```java
public MergeStrategy getStrategy()
```

Gets the merge strategy to use.

**Returns**

The merge strategy

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:37`_

## CagraMergeParams.MergeStrategy

```java
public enum MergeStrategy
```

Strategy to use when merging CAGRA indexes.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:44`_

**Constants**

| Name | Description |
| --- | --- |
| `PHYSICAL(0)` |  |
| `LOGICAL(1)` |  |

### value

```java
public final int value
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:49`_

## CagraMergeParams.Builder

```java
public static class Builder
```

Builder class for `CagraMergeParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:59`_

### withOutputIndexParams

```java
public Builder withOutputIndexParams(CagraIndexParams outputIndexParams)
```

Sets the index parameters for the output index.

**Parameters**

| Name | Description |
| --- | --- |
| `outputIndexParams` | Index parameters to use for the output index |

**Returns**

This builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:69`_

### withStrategy

```java
public Builder withStrategy(MergeStrategy strategy)
```

Sets the merge strategy.

**Parameters**

| Name | Description |
| --- | --- |
| `strategy` | The merge strategy to use |

**Returns**

This builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:80`_

### build

```java
public CagraMergeParams build()
```

Builds the `CagraMergeParams` object.

**Returns**

The built parameters

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraMergeParams.java:90`_

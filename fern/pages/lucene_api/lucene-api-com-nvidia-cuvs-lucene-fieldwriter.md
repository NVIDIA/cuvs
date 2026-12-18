---
slug: api-reference/lucene-api-com-nvidia-cuvs-lucene-fieldwriter
---

# FieldWriter

_Java package: `com.nvidia.cuvs.lucene`_

```java
public class FieldWriter extends KnnFieldVectorsWriter<Object>
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/FieldWriter.java:20`_

## Public and Protected Members

### FieldWriter

```java
@SuppressWarnings("unchecked") public FieldWriter(QuantizationType quantizationType, FieldInfo fieldInfo, FlatFieldVectorsWriter<?> flatFieldVectorsWriter)
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/FieldWriter.java:31`_

### addValue

```java
@Override public void addValue(int docID, Object vectorValue) throws IOException
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/FieldWriter.java:41`_

### copyValue

```java
@Override public Object copyValue(Object vectorValue)
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/FieldWriter.java:75`_

### ramBytesUsed

```java
@Override public long ramBytesUsed()
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/FieldWriter.java:80`_

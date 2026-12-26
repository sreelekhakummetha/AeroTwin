import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { BladeMeshData, CollocationData, ColormapName, FieldMode, SensorInfo } from "../types";
import { sampleColormap } from "../utils/colormaps";

interface Props {
  meshData: BladeMeshData;
  values: number[];
  valueRange: [number, number];
  colormap: ColormapName;
  mode: FieldMode;
  showWireframe: boolean;
  showSensors: boolean;
  showCooling: boolean;
  showCollocation: boolean;
  clipSpan: number; // 0..1 (1 = show full blade)
  collocation: CollocationData | null;
  cameraPreset: { name: string; seq: number } | null;
  probePos: [number, number, number] | null;
  onProbe: (pos: [number, number, number], sensor?: SensorInfo) => void;
}

export const TurbineViewport3D: React.FC<Props> = ({
  meshData,
  values,
  valueRange,
  colormap,
  showWireframe,
  showSensors,
  showCooling,
  showCollocation,
  clipSpan,
  collocation,
  cameraPreset,
  probePos,
  onProbe,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    bladeMesh: THREE.Mesh;
    wireMesh: THREE.LineSegments;
    coolingGroup: THREE.Group;
    sensorGroup: THREE.Group;
    collocGroup: THREE.Group;
    probeMarker: THREE.Mesh;
    clipPlane: THREE.Plane;
    colorAttr: THREE.BufferAttribute;
    sensorMeshes: THREE.Mesh[];
  } | null>(null);

  // Store latest callback & sensor list in refs so click listener stays fresh
  const onProbeRef = useRef(onProbe);
  onProbeRef.current = onProbe;
  const sensorsRef = useRef(meshData.sensors);
  sensorsRef.current = meshData.sensors;

  // Build scene once when meshData arrives
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const width = host.clientWidth || 800;
    const height = host.clientHeight || 520;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.localClippingEnabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    // Camera oriented with Z-up matching aerospace blade span coordinate
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.01, 25);
    camera.up.set(0, 0, 1);
    camera.position.set(1.15, -1.25, 0.92);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 0.5);
    controls.minDistance = 0.45;
    controls.maxDistance = 4.2;
    controls.update();

    // Studio three-point lighting
    const hemi = new THREE.HemisphereLight(0xdcebff, 0x1e293b, 0.85);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.95);
    keyLight.position.set(2.2, -1.8, 2.6);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-2.0, 2.2, 1.4);
    scene.add(rimLight);
    const fillLight = new THREE.DirectionalLight(0xf97316, 0.25);
    fillLight.position.set(0.5, 2.5, -0.5);
    scene.add(fillLight);

    // Subtle platform grid at blade root (z = 0)
    const grid = new THREE.GridHelper(1.6, 16, 0x263a57, 0x142033);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.002;
    scene.add(grid);

    // Hub platform pedestal ring
    const diskGeo = new THREE.CylinderGeometry(0.38, 0.41, 0.035, 48);
    diskGeo.rotateX(Math.PI / 2);
    const diskMat = new THREE.MeshStandardMaterial({
      color: 0x162030,
      metalness: 0.72,
      roughness: 0.38,
    });
    const disk = new THREE.Mesh(diskGeo, diskMat);
    disk.position.z = -0.02;
    scene.add(disk);

    // Clipping plane (keeps z <= clipSpan)
    const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1.05);

    // Build turbine blade BufferGeometry
    const numVerts = meshData.vertices.length;
    const positions = new Float32Array(numVerts * 3);
    const normals = new Float32Array(numVerts * 3);
    const colors = new Float32Array(numVerts * 3);
    for (let i = 0; i < numVerts; i++) {
      positions[i * 3] = meshData.vertices[i][0];
      positions[i * 3 + 1] = meshData.vertices[i][1];
      positions[i * 3 + 2] = meshData.vertices[i][2];
      normals[i * 3] = meshData.normals[i][0];
      normals[i * 3 + 1] = meshData.normals[i][1];
      normals[i * 3 + 2] = meshData.normals[i][2];
      colors[i * 3] = 0.2;
      colors[i * 3 + 1] = 0.4;
      colors[i * 3 + 2] = 0.8;
    }
    const indices = new Uint32Array(meshData.faces.length * 3);
    for (let i = 0; i < meshData.faces.length; i++) {
      indices[i * 3] = meshData.faces[i][0];
      indices[i * 3 + 1] = meshData.faces[i][1];
      indices[i * 3 + 2] = meshData.faces[i][2];
    }

    const bladeGeo = new THREE.BufferGeometry();
    bladeGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    bladeGeo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    const colorAttr = new THREE.BufferAttribute(colors, 3);
    bladeGeo.setAttribute("color", colorAttr);
    bladeGeo.setIndex(new THREE.BufferAttribute(indices, 1));

    const bladeMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.36,
      metalness: 0.18,
      side: THREE.DoubleSide,
      clippingPlanes: [clipPlane],
      transparent: false,
      opacity: 1.0,
    });
    const bladeMesh = new THREE.Mesh(bladeGeo, bladeMat);
    scene.add(bladeMesh);

    // Wireframe CAD overlay
    const wireGeo = new THREE.WireframeGeometry(bladeGeo);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.12,
      clippingPlanes: [clipPlane],
    });
    const wireMesh = new THREE.LineSegments(wireGeo, wireMat);
    wireMesh.visible = showWireframe;
    scene.add(wireMesh);

    // Internal serpentine cooling channels (3 tubes)
    const coolingGroup = new THREE.Group();
    meshData.cooling_channels.forEach((ch, idx) => {
      const curvePts = ch.points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const curve = new THREE.CatmullRomCurve3(curvePts);
      const tubeGeo = new THREE.TubeGeometry(curve, 32, ch.radius, 12, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: idx === 0 ? 0x0ea5e9 : idx === 1 ? 0x38bdf8 : 0x7dd3fc,
        emissive: 0x0284c7,
        emissiveIntensity: 0.55,
        roughness: 0.25,
        metalness: 0.1,
      });
      coolingGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
    });
    coolingGroup.visible = showCooling;
    scene.add(coolingGroup);

    // Thermocouple sensor markers
    const sensorGroup = new THREE.Group();
    const sensorMeshes: THREE.Mesh[] = [];
    meshData.sensors.forEach((s: any) => {
      const isTrain = s.is_training_sensor;
      const geo = new THREE.SphereGeometry(isTrain ? 0.0145 : 0.012, 16, 16);
      const mat = new THREE.MeshStandardMaterial({
        color: isTrain ? 0x38bdf8 : 0x10b981,
        emissive: isTrain ? 0x0284c7 : 0x059669,
        emissiveIntensity: 0.7,
        roughness: 0.2,
      });
      const sm = new THREE.Mesh(geo, mat);
      sm.position.set(s.position[0], s.position[1], s.position[2]);
      sm.userData = { sensor: s };
      // Slight offset along outward normal so marker floats clearly on surface
      const n = meshData.normals[s.vertex_index];
      if (n) {
        sm.position.x += n[0] * 0.008;
        sm.position.y += n[1] * 0.008;
      }
      sensorGroup.add(sm);
      sensorMeshes.push(sm);
    });
    sensorGroup.visible = showSensors;
    scene.add(sensorGroup);

    // Collocation cloud group (populated when collocation arrives)
    const collocGroup = new THREE.Group();
    collocGroup.visible = showCollocation;
    scene.add(collocGroup);

    // Live probe indicator sphere
    const probeMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.016, 18, 18),
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        emissive: 0xf97316,
        emissiveIntensity: 1.0,
      })
    );
    probeMarker.visible = false;
    scene.add(probeMarker);

    // Click raycasting for live PyTorch point-probing (ignore drags)
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;
    const handlePointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const handlePointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (dist > 6) return; // Dragged camera
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      if (sensorGroup.visible) {
        const sHits = raycaster.intersectObjects(sensorMeshes, false);
        if (sHits.length > 0) {
          const s = sHits[0].object.userData.sensor as SensorInfo;
          onProbeRef.current(s.position, s);
          return;
        }
      }
      const bHits = raycaster.intersectObject(bladeMesh, false);
      if (bHits.length > 0) {
        const p = bHits[0].point;
        onProbeRef.current([p.x, p.y, Math.max(0, Math.min(1, p.z))]);
      }
    };
    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    // Resize observer
    const onResize = () => {
      const w = host.clientWidth || 800;
      const h = host.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(onResize);
    ro.observe(host);

    // Render loop
    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    sceneRef.current = {
      renderer,
      scene,
      camera,
      controls,
      bladeMesh,
      wireMesh,
      coolingGroup,
      sensorGroup,
      collocGroup,
      probeMarker,
      clipPlane,
      colorAttr,
      sensorMeshes,
    };

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      renderer.dispose();
      sceneRef.current = null;
    };
  }, [meshData]);

  // Populate collocation point cloud when available
  useEffect(() => {
    const s = sceneRef.current;
    if (!s || !collocation) return;
    while (s.collocGroup.children.length > 0) {
      s.collocGroup.remove(s.collocGroup.children[0]);
    }
    const makeCloud = (pts: [number, number, number][], color: number, size: number) => {
      const arr = new Float32Array(pts.length * 3);
      for (let i = 0; i < pts.length; i++) {
        arr[i * 3] = pts[i][0];
        arr[i * 3 + 1] = pts[i][1];
        arr[i * 3 + 2] = pts[i][2];
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
      const m = new THREE.PointsMaterial({ color, size, transparent: true, opacity: 0.72 });
      return new THREE.Points(g, m);
    };
    s.collocGroup.add(makeCloud(collocation.interior, 0x38bdf8, 0.011));
    s.collocGroup.add(makeCloud(collocation.boundary, 0xf59e0b, 0.012));
  }, [collocation, meshData]);

  // Update vertex colors smoothly on every timeline frame or mode/colormap change
  useEffect(() => {
    const s = sceneRef.current;
    if (!s || !values || values.length === 0) return;
    const [vmin, vmax] = valueRange;
    const span = Math.max(vmax - vmin, 1e-6);
    const arr = s.colorAttr.array as Float32Array;
    const n = Math.min(values.length, arr.length / 3);
    for (let i = 0; i < n; i++) {
      const norm = (values[i] - vmin) / span;
      const [r, g, b] = sampleColormap(norm, colormap);
      arr[i * 3] = r;
      arr[i * 3 + 1] = g;
      arr[i * 3 + 2] = b;
    }
    s.colorAttr.needsUpdate = true;
  }, [values, valueRange, colormap]);

  // Update layer visibility and clipping plane
  useEffect(() => {
    const s = sceneRef.current;
    if (!s) return;
    s.wireMesh.visible = showWireframe;
    s.sensorGroup.visible = showSensors;
    s.coolingGroup.visible = showCooling;
    s.collocGroup.visible = showCollocation;
    s.clipPlane.constant = clipSpan >= 0.995 ? 1.5 : clipSpan;

    // Make blade semi-transparent when cooling X-ray or collocation cloud is toggled on
    const mat = s.bladeMesh.material as THREE.MeshStandardMaterial;
    const xray = showCooling || showCollocation;
    mat.transparent = xray;
    mat.opacity = showCollocation ? 0.24 : showCooling ? 0.56 : 1.0;
    mat.depthWrite = !showCollocation;
    mat.needsUpdate = true;
  }, [showWireframe, showSensors, showCooling, showCollocation, clipSpan]);

  // Update probe marker
  useEffect(() => {
    const s = sceneRef.current;
    if (!s) return;
    if (probePos) {
      s.probeMarker.visible = true;
      s.probeMarker.position.set(probePos[0], probePos[1], probePos[2]);
    } else {
      s.probeMarker.visible = false;
    }
  }, [probePos]);

  // Handle camera preset transitions
  useEffect(() => {
    const s = sceneRef.current;
    if (!s || !cameraPreset) return;
    const presets: Record<string, [number, number, number]> = {
      Iso: [1.15, -1.25, 0.92],
      LE: [-1.45, -0.35, 0.52],
      Suction: [0.05, 1.55, 0.52],
      Pressure: [0.05, -1.55, 0.52],
      Tip: [0.15, -0.45, 2.05],
    };
    const p = presets[cameraPreset.name];
    if (p) {
      s.camera.position.set(p[0], p[1], p[2]);
      s.controls.target.set(0, 0, 0.5);
      s.controls.update();
    }
  }, [cameraPreset]);

  return <div ref={hostRef} className="canvas-host" />;
};
